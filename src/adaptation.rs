//! Contract-driven workflows. These paths never execute generated code or tools.
use crate::{
    engine::{Engine, Run, Settings},
    knowledge::{Dataset, Knowledge, Row, Split},
    training::{self, Adapter, TrainConfig},
};
use anyhow::{ensure, Context, Result};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::{
    collections::{BTreeMap, BTreeSet},
    sync::atomic::{AtomicBool, Ordering},
};

pub const KINDS: [&str; 3] = ["tools", "structured", "behavior"];
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Suite {
    pub active: String,
    pub tasks: BTreeMap<String, TaskProject>,
    pub document_history: Vec<Value>,
    pub document_step: String,
    pub document_question: String,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Example {
    pub input: String,
    pub expected: Value,
    pub split: String,
    #[serde(default)]
    pub group: String,
}
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Rules {
    pub contains: Vec<String>,
    pub excludes: Vec<String>,
    pub max_chars: Option<usize>,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct TaskProject {
    pub instructions: String,
    pub schema: Value,
    pub format: String,
    pub cases: Vec<Example>,
    pub rules: Rules,
    pub step: String,
    pub draft: String,
    pub history: Vec<Value>,
    pub reports: Vec<Value>,
    pub adapter_revision: Option<String>,
    #[serde(skip)]
    pub adapter: Option<Adapter>,
}
impl Default for TaskProject {
    fn default() -> Self {
        Self {
            instructions: String::new(),
            schema: json!({"type":"object","properties":{},"additionalProperties":false}),
            format: "json".into(),
            cases: vec![],
            rules: Rules::default(),
            step: "setup".into(),
            draft: String::new(),
            history: vec![],
            reports: vec![],
            adapter_revision: None,
            adapter: None,
        }
    }
}
impl Suite {
    pub fn migrate(&mut self, legacy: Option<&crate::tool_studio::Studio>) {
        if self.active.is_empty() {
            self.active = if legacy.is_some() {
                "tools"
            } else {
                "documents"
            }
            .into();
        }
        if let Some(studio) = legacy {
            self.tasks.entry("tools".into()).or_insert_with(|| {
                let mut task=TaskProject::example("tools");
                task.schema=tool_schema(&studio.tools.iter().map(|t|json!({"name":t.name,"description":t.description,"parameters":t.parameters})).collect::<Vec<_>>()).unwrap_or(task.schema);
                task.cases=studio.cases.iter().map(|c|Example{input:c.text.clone(),expected:c.expected.clone(),split:c.split.clone(),group:String::new()}).collect();task
            });
        }
    }
    pub fn validate(&self) -> Result<()> {
        ensure!(
            self.active.is_empty()
                || ["documents", "tools", "structured", "behavior"].contains(&self.active.as_str()),
            "Unknown workflow"
        );
        ensure!(
            self.tasks.len() <= 3 && self.document_history.len() <= 20,
            "Workflow history exceeds limit"
        );
        for (kind, task) in &self.tasks {
            task.validate(kind)?;
            if let Some(a) = &task.adapter {
                a.validate()?;
            }
        }
        Ok(())
    }
    pub fn view(&self) -> Value {
        let mut v = serde_json::to_value(self).unwrap();
        for (kind, t) in &self.tasks {
            v["tasks"][kind]["revision"] = json!(t.revision(kind));
            v["tasks"][kind]["adapter"]=t.adapter.as_ref().map(|a|json!({"rank":a.rank,"target":a.target(),"matrices":a.matrix_names(),"report":a.report,"fingerprint":training::fingerprint(a).ok()})).unwrap_or(Value::Null);
            if kind == "behavior" {
                if let Some(reports) = v["tasks"][kind]["reports"].as_array_mut() {
                    for report in reports {
                        if let Some(rows) = report["rows"].as_array_mut() {
                            for row in rows {
                                for version in ["base", "adapter"] {
                                    if let Some(result) = row.get_mut(version) {
                                        match result["review"].as_str() {
                                            Some("accepted") => review_result(result, true),
                                            Some("rejected") => review_result(result, false),
                                            _ => result["pass"] = Value::Null,
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
            // Enrich old same-contract runs for display; stored responses and verdicts stay intact.
            for (index, run) in t.history.iter().enumerate() {
                if run.get("diagnostics").is_none() && run["revision"] == t.revision(kind) {
                    if let Some(completion) = run["completion"].as_str() {
                        let score = t.score(kind, completion, None);
                        for key in ["diagnostics", "suggestion"] {
                            v["tasks"][kind]["history"][index][key] = score[key].clone();
                        }
                    }
                }
            }
        }
        v
    }
}
pub fn tool_schema(tools: &[Value]) -> Result<Value> {
    ensure!(
        !tools.is_empty() && tools.len() <= 24,
        "Provide between 1 and 24 tool definitions"
    );
    let mut variants = Vec::new();
    let mut names = BTreeSet::new();
    for entry in tools {
        let t = entry.get("function").unwrap_or(entry);
        let name = t["name"].as_str().context("Each tool needs a name")?;
        ensure!(
            !name.is_empty() && names.insert(name),
            "Empty or duplicate tool name"
        );
        schema_check(&t["parameters"], 0)?;
        variants.push(json!({"type":"object","description":t["description"].as_str().unwrap_or(""),"properties":{"name":{"const":name},"arguments":t["parameters"]},"required":["name","arguments"],"additionalProperties":false}));
    }
    variants.push(json!({"type":"object","properties":{"reply":{"type":"string","minLength":1}},"required":["reply"],"additionalProperties":false}));
    Ok(json!({"oneOf":variants}))
}
pub fn import_contract(value: Value) -> Result<Value> {
    let schema = if let Some(tools) = value.as_array().or_else(|| value["tools"].as_array()) {
        tool_schema(tools)?
    } else {
        value.get("output_schema").cloned().unwrap_or(value)
    };
    schema_check(&schema, 0)?;
    Ok(schema)
}
// Deliberately bounded JSON Schema subset. Unsupported keywords fail explicitly.
pub fn schema_check(schema: &Value, depth: usize) -> Result<()> {
    ensure!(depth <= 12, "Schema nesting exceeds 12 levels");
    if schema.is_boolean() {
        return Ok(());
    }
    let s = schema
        .as_object()
        .context("Schema must be an object or boolean")?;
    for (key, v) in s {
        ensure!(
            [
                "$schema",
                "title",
                "description",
                "type",
                "properties",
                "required",
                "additionalProperties",
                "items",
                "enum",
                "const",
                "anyOf",
                "oneOf",
                "allOf",
                "minimum",
                "maximum",
                "minLength",
                "maxLength",
                "minItems",
                "maxItems"
            ]
            .contains(&key.as_str()),
            "Unsupported JSON Schema keyword: {key}"
        );
        match key.as_str() {
            "type" => {
                let ts: Vec<_> = if let Some(a) = v.as_array() {
                    a.iter().collect()
                } else {
                    vec![v]
                };
                ensure!(
                    !ts.is_empty()
                        && ts.iter().all(|t| t.as_str().is_some_and(|s| [
                            "object", "array", "string", "number", "integer", "boolean", "null"
                        ]
                        .contains(&s))),
                    "Invalid schema type"
                );
            }
            "properties" => {
                for (name, child) in v.as_object().context("properties must be an object")? {
                    schema_check(child, depth + 1).with_context(|| format!("Property {name}"))?;
                }
            }
            "items" | "additionalProperties" => schema_check(v, depth + 1)?,
            "oneOf" | "anyOf" | "allOf" => {
                let list = v.as_array().context("Schema variants must be an array")?;
                ensure!(
                    !list.is_empty() && list.len() <= 32,
                    "Invalid schema variants"
                );
                for child in list {
                    schema_check(child, depth + 1)?;
                }
            }
            "required" => {
                ensure!(
                    v.as_array().is_some_and(|a| a.iter().all(Value::is_string)),
                    "required must contain property names"
                );
            }
            "enum" => ensure!(
                v.as_array().is_some_and(|a| !a.is_empty()),
                "enum must be a non-empty array"
            ),
            "minimum" | "maximum" => ensure!(v.is_number(), "Bounds must be numbers"),
            "minLength" | "maxLength" | "minItems" | "maxItems" => {
                ensure!(v.is_u64(), "Length bounds must be non-negative integers")
            }
            _ => {}
        }
    }
    Ok(())
}
pub fn schema_validate(s: &Value, v: &Value) -> Result<()> {
    if s == &json!(true) {
        return Ok(());
    }
    ensure!(s != &json!(false), "Value prohibited by schema");
    for (key, exact) in [("oneOf", true), ("anyOf", false)] {
        if let Some(a) = s[key].as_array() {
            let n = a.iter().filter(|x| schema_validate(x, v).is_ok()).count();
            ensure!(
                if exact { n == 1 } else { n > 0 },
                "Value does not match {key}"
            );
        }
    }
    if let Some(a) = s["allOf"].as_array() {
        for x in a {
            schema_validate(x, v)?;
        }
    }
    if let Some(c) = s.get("const") {
        ensure!(v == c, "Unexpected constant");
    }
    if let Some(a) = s["enum"].as_array() {
        ensure!(a.contains(v), "Value outside enum");
    }
    let check_type = |t: &str| match t {
        "object" => v.is_object(),
        "array" => v.is_array(),
        "string" => v.is_string(),
        "boolean" => v.is_boolean(),
        "null" => v.is_null(),
        "number" => v.is_number(),
        "integer" => v.as_f64().is_some_and(|x| x.fract() == 0.0),
        _ => false,
    };
    if let Some(t) = s.get("type") {
        ensure!(
            t.as_str().is_some_and(check_type)
                || t.as_array()
                    .is_some_and(|a| a.iter().any(|t| t.as_str().is_some_and(check_type))),
            "Wrong value type"
        );
    }
    if let Some(obj) = v.as_object() {
        for r in s["required"].as_array().into_iter().flatten() {
            ensure!(
                obj.contains_key(r.as_str().unwrap()),
                "Missing property: {r}"
            );
        }
        for (k, x) in obj {
            if let Some(p) = s["properties"].get(k) {
                schema_validate(p, x).with_context(|| format!("Property {k}"))?;
            } else if let Some(p) = s.get("additionalProperties") {
                schema_validate(p, x).with_context(|| format!("Additional property {k}"))?;
            }
        }
    }
    if let Some(a) = v.as_array() {
        bounds(s, a.len() as f64, "minItems", "maxItems")?;
        if let Some(p) = s.get("items") {
            for x in a {
                schema_validate(p, x)?;
            }
        }
    }
    if let Some(x) = v.as_str() {
        bounds(s, x.chars().count() as f64, "minLength", "maxLength")?;
    }
    if let Some(x) = v.as_f64() {
        bounds(s, x, "minimum", "maximum")?;
    }
    Ok(())
}
fn bounds(s: &Value, x: f64, min: &str, max: &str) -> Result<()> {
    ensure!(
        s[min].as_f64().is_none_or(|m| x >= m) && s[max].as_f64().is_none_or(|m| x <= m),
        "Value outside {min}/{max}"
    );
    Ok(())
}

/// Explain the closest schema alternative without changing the model output.
pub fn diagnose(s: &Value, v: &Value, path: &str) -> Vec<Value> {
    if schema_validate(s, v).is_ok() {
        return vec![];
    }
    let issue = |code: &str, expected: Value, actual: Value| json!({"code":code,"path":path,"expected":expected,"actual":actual});
    for key in ["oneOf", "anyOf"] {
        if let Some(variants) = s[key].as_array() {
            if key == "oneOf"
                && variants
                    .iter()
                    .filter(|x| schema_validate(x, v).is_ok())
                    .count()
                    > 1
            {
                return vec![issue("ambiguous_variant", json!(1), Value::Null)];
            }
            let closest = variants.iter().min_by_key(|x| {
                let named = x["properties"]["name"].get("const");
                let name_match =
                    named.is_some_and(|n| v.get("name").or_else(|| v.get("tool")) == Some(n));
                (if name_match { 0 } else { 1 }, diagnose(x, v, path).len())
            });
            return closest
                .map(|x| diagnose(x, v, path))
                .unwrap_or_else(|| vec![issue("schema", s.clone(), v.clone())]);
        }
    }
    let mut out = vec![];
    if let Some(types) = s.get("type") {
        let only = json!({"type":types});
        if schema_validate(&only, v).is_err() {
            return vec![issue(
                "type",
                types.clone(),
                json!(if v.is_object() {
                    "object"
                } else if v.is_array() {
                    "array"
                } else if v.is_string() {
                    "string"
                } else if v.is_boolean() {
                    "boolean"
                } else if v.is_null() {
                    "null"
                } else {
                    "number"
                }),
            )];
        }
    }
    if let Some(obj) = v.as_object() {
        for key in s["required"]
            .as_array()
            .into_iter()
            .flatten()
            .filter_map(Value::as_str)
        {
            if !obj.contains_key(key) {
                out.push(json!({"code":"missing","path":format!("{path}.{key}"),"expected":s["properties"][key],"actual":null}));
            }
        }
        for (key, value) in obj {
            let p = format!("{path}.{key}");
            if let Some(rule) = s["properties"].get(key) {
                out.extend(diagnose(rule, value, &p));
            } else if s["additionalProperties"] == false {
                out.push(json!({"code":"unexpected","path":p,"expected":null,"actual":value}));
            } else if let Some(rule) = s.get("additionalProperties") {
                out.extend(diagnose(rule, value, &p));
            }
        }
    }
    if let Some(values) = v.as_array() {
        if let Some(rule) = s.get("items") {
            for (i, value) in values.iter().enumerate() {
                out.extend(diagnose(rule, value, &format!("{path}[{i}]")));
            }
        }
    }
    if let Some(c) = s.get("const") {
        if c != v {
            out.push(issue("constant", c.clone(), v.clone()));
        }
    }
    if let Some(values) = s["enum"].as_array() {
        if !values.contains(v) {
            out.push(issue("enum", json!(values), v.clone()));
        }
    }
    if let Some(rules) = s["allOf"].as_array() {
        for rule in rules {
            out.extend(diagnose(rule, v, path));
        }
    }
    if out.is_empty() {
        out.push(issue("constraint", s.clone(), v.clone()));
    }
    out.truncate(12);
    out
}

fn suggested_json(schema: &Value, value: &Value) -> Option<Value> {
    let mut candidate = value.clone();
    if let Some(obj) = candidate.as_object_mut() {
        if !obj.contains_key("name") && obj.contains_key("tool") {
            let tool = obj.remove("tool")?;
            obj.insert("name".into(), tool);
        }
    }
    (candidate != *value && schema_validate(schema, &candidate).is_ok()).then_some(candidate)
}

impl TaskProject {
    pub fn example(kind: &str) -> Self {
        let mut t = Self::default();
        match kind {
            "tools" => {
                let studio = crate::tool_studio::Studio::default();
                t.schema=tool_schema(&studio.tools.iter().map(|s|json!({"name":s.name,"description":s.description,"parameters":s.parameters})).collect::<Vec<_>>()).unwrap();
                t.instructions="Select one tool when explicitly requested. Ask for missing details. Never invent argument values. For ordinary questions or clarification return a reply.".into();
                t.cases = studio
                    .cases
                    .into_iter()
                    .map(|c| Example {
                        input: c.text,
                        expected: c.expected,
                        split: c.split,
                        group: String::new(),
                    })
                    .collect();
                t.draft = "Открой входную дверь".into();
            }
            "structured" => {
                t.instructions =
                    "Extract a person's name and age. Use null for an age that is not stated."
                        .into();
                t.schema = json!({"type":"object","properties":{"name":{"type":"string"},"age":{"type":["integer","null"]}},"required":["name","age"],"additionalProperties":false});
                t.draft = "Maya is 28 years old.".into();
                t.cases = vec![
                    ex("Alex is 30.", json!({"name":"Alex","age":30}), "train"),
                    ex(
                        "Meet Sara, aged 24.",
                        json!({"name":"Sara","age":24}),
                        "train",
                    ),
                    ex(
                        "Maya is 28 years old.",
                        json!({"name":"Maya","age":28}),
                        "test",
                    ),
                    ex(
                        "The person's name is Omar; no age is given.",
                        json!({"name":"Omar","age":null}),
                        "test",
                    ),
                ];
            }
            "behavior" => {
                t.format = "text".into();
                t.instructions="Write a concise, polite support reply. Start with 'Hello.' Never claim an action was completed. Ask for the order number when needed.".into();
                t.rules = Rules {
                    contains: vec!["Hello.".into()],
                    excludes: vec!["refund completed".into()],
                    max_chars: Some(240),
                };
                t.draft = "I need a refund.".into();
                t.cases = vec![
                    ex(
                        "Please return my payment.",
                        json!("Hello. Please share your order number."),
                        "train",
                    ),
                    ex(
                        "My package is missing.",
                        json!("Hello. Please share your order number so we can investigate."),
                        "train",
                    ),
                    ex(
                        "I need a refund.",
                        json!("Hello. Please share your order number."),
                        "test",
                    ),
                ];
            }
            _ => {}
        }
        t
    }
    pub fn revision(&self, kind: &str) -> String {
        crate::knowledge::digest(json!({"kind":kind,"instructions":self.instructions,"schema":self.schema,"format":self.format,"rules":self.rules,"cases":self.cases}).to_string().as_bytes())
    }
    pub fn validate(&self, kind: &str) -> Result<()> {
        ensure!(KINDS.contains(&kind), "Unknown adaptation task");
        ensure!(
            self.instructions.len() <= 8000
                && self.schema.to_string().len() <= 64000
                && self.cases.len() <= crate::knowledge::MAX_ROWS
                && self.history.len() <= 20
                && self.reports.len() <= 10,
            "Task exceeds size limits"
        );
        ensure!(
            ["json", "tool_tag", "text"].contains(&self.format.as_str()),
            "Unsupported output format"
        );
        ensure!(
            kind == "behavior" || self.format != "text",
            "Structured tasks require a JSON output format"
        );
        schema_check(&self.schema, 0)?;
        let mut seen = BTreeSet::new();
        let mut groups = BTreeMap::new();
        for c in &self.cases {
            ensure!(
                !c.input.trim().is_empty()
                    && c.input.len() <= 4000
                    && c.expected.to_string().len() <= 4000,
                "Invalid scenario size"
            );
            ensure!(
                ["train", "validation", "test"].contains(&c.split.as_str()),
                "Unknown scenario split"
            );
            ensure!(
                seen.insert(c.input.trim().to_lowercase()),
                "Duplicate requests across scenarios"
            );
            if !c.group.is_empty() {
                ensure!(
                    groups
                        .insert(&c.group, &c.split)
                        .is_none_or(|s| s == &c.split),
                    "Scenario group appears in different splits"
                );
            }
            if kind == "behavior" {
                ensure!(
                    c.expected.is_string(),
                    "Behavior scenarios need a reference text"
                );
            } else if kind == "tools" && c.expected == json!({"reply":true}) {
                ensure!(c.split != "train", "Training needs the actual reply text");
            } else {
                schema_validate(&self.schema, &c.expected)
                    .context("Expected output does not match contract")?;
            }
        }
        Ok(())
    }
    /// Keep source indices and raw inputs; common instructions are added by the trainer.
    fn training_dataset(&self, kind: &str) -> Result<Dataset> {
        self.validate(kind)?;
        ensure!(
            self.cases.iter().any(|c| c.split == "test"),
            "Keep separate held-out test scenarios before training"
        );
        let rows = self
            .cases
            .iter()
            .enumerate()
            .filter(|(_, c)| c.split != "test")
            .map(|(i, c)| Row {
                id: format!("scenario-{i}"),
                group: if c.group.is_empty() {
                    format!("scenario-{i}")
                } else {
                    c.group.clone()
                },
                split: if c.split == "validation" {
                    Split::Validation
                } else {
                    Split::Train
                },
                question: c.input.clone(),
                answers: vec![self.target(&c.expected)],
                page: None,
                document: "contract".into(),
            })
            .collect();
        let dataset = Dataset { rows };
        dataset.validate()?;
        Ok(dataset)
    }

    pub fn prompt(&self, kind: &str, input: &str) -> String {
        if kind == "behavior" {
            return format!("{}\nUser: {}", self.instructions, input);
        }
        let framing = if self.format == "tool_tag" {
            "Wrap the JSON in <tool_call> and </tool_call>."
        } else {
            "Return only JSON without markdown or extra text."
        };
        // Compact the standard tool-list contract without truncating descriptions or types.
        if kind == "tools" {
            if let Some(variants) = self.schema["oneOf"].as_array() {
                if variants.iter().all(|v| {
                    v["properties"]["name"]["const"].is_string()
                        || v["properties"].get("reply").is_some()
                }) {
                    let tools = variants
                        .iter()
                        .filter(|v| v["properties"]["name"]["const"].is_string())
                        .map(|v| {
                            let args = &v["properties"]["arguments"];
                            let fields = args["properties"]
                                .as_object()
                                .map(|p| {
                                    p.iter()
                                        .map(|(n, s)| {
                                            format!(
                                                "{}{}:{}",
                                                n,
                                                if args["required"]
                                                    .as_array()
                                                    .is_some_and(|a| a.contains(&json!(n)))
                                                {
                                                    ""
                                                } else {
                                                    "?"
                                                },
                                                s
                                            )
                                        })
                                        .collect::<Vec<_>>()
                                        .join(", ")
                                })
                                .unwrap_or_default();
                            format!(
                                "{}({fields}): {}",
                                v["properties"]["name"]["const"].as_str().unwrap(),
                                v["description"].as_str().unwrap_or("")
                            )
                        })
                        .collect::<Vec<_>>()
                        .join("\n");
                    return format!("{}\n{framing} Use {{\"name\":\"tool\",\"arguments\":{{}}}} or {{\"reply\":\"answer or clarification\"}}. No extra fields.\nTools:\n{tools}\nUser: {input}",self.instructions);
                }
            }
        }
        format!(
            "{}\n{}\nOutput JSON Schema: {}\nUser: {}",
            self.instructions, framing, self.schema, input
        )
    }
    pub fn target(&self, v: &Value) -> String {
        let s = if self.format == "text" {
            v.as_str().unwrap_or("").to_owned()
        } else {
            v.to_string()
        };
        if self.format == "tool_tag" {
            format!("<tool_call>{s}</tool_call>")
        } else {
            s
        }
    }
    pub fn score(&self, kind: &str, raw: &str, expected: Option<&Value>) -> Value {
        if kind == "behavior" {
            let checks=self.rules.contains.iter().map(|s|json!({"rule":format!("Contains: {s}"),"pass":raw.contains(s)}))
                .chain(self.rules.excludes.iter().map(|s|json!({"rule":format!("Excludes: {s}"),"pass":!raw.contains(s)})))
                .chain(self.rules.max_chars.map(|n|json!({"rule":format!("At most {n} characters"),"pass":raw.chars().count()<=n}))).collect::<Vec<_>>();
            let passed = checks.iter().all(|c| c["pass"] == true);
            return json!({"raw":raw,"checks":checks,"format_ok":true,"rules_ok":passed,"exact":expected.and_then(Value::as_str).map(|s|s.trim()==raw.trim()),"pass":null,"review":"pending","note":"Rules do not establish semantic quality. Human review required."});
        }
        let parsed =
            (|| -> Result<Value> {
                let s = raw.trim();
                let s = if self.format == "tool_tag" {
                    s.strip_prefix("<tool_call>")
                        .and_then(|s| s.strip_suffix("</tool_call>"))
                        .context("Missing tool_call framing")?
                        .trim()
                } else {
                    s
                };
                Ok(crate::strict_json::parse(s)
                    .context("Invalid JSON; raw output was not repaired")?)
            })();
        match parsed {
            Err(e) => {
                let fenced = raw
                    .trim()
                    .strip_prefix("```json")
                    .or_else(|| raw.trim().strip_prefix("```"))
                    .and_then(|s| s.strip_suffix("```"));
                let suggestion = fenced
                    .and_then(|s| crate::strict_json::parse(s.trim()).ok())
                    .filter(|v| schema_validate(&self.schema, v).is_ok());
                json!({"raw":raw,"format_ok":false,"schema_ok":false,"pass":false,"error":format!("{e:#}"),"diagnostics":[{"code":if self.format=="tool_tag"{"framing"}else{"json"},"path":"$"}],"suggestion":suggestion})
            }
            Ok(value) => {
                let validation = schema_validate(&self.schema, &value);
                let schema_ok = validation.is_ok();
                let exact = expected.map(|e| {
                    if kind == "tools" && e == &json!({"reply":true}) {
                        value["reply"].is_string()
                    } else {
                        e == &value
                    }
                });
                let tool_ok = expected.filter(|_| kind == "tools").map(|e| {
                    if e.get("reply").is_some() {
                        value["reply"].is_string()
                    } else {
                        e["name"] == value["name"]
                    }
                });
                let arguments_ok = expected.filter(|_| kind == "tools").map(|e| {
                    if e.get("reply").is_some() {
                        exact == Some(true)
                    } else {
                        e["arguments"] == value["arguments"]
                    }
                });
                let diagnostics = diagnose(&self.schema, &value, "$");
                let suggestion = suggested_json(&self.schema, &value);
                json!({"raw":raw,"parsed":value,"format_ok":true,"schema_ok":schema_ok,"exact":exact,"tool_ok":tool_ok,"arguments_ok":arguments_ok,"pass":exact.map(|x|x&&schema_ok),"error":validation.err().map(|e|format!("{e:#}")),"diagnostics":diagnostics,"suggestion":suggestion})
            }
        }
    }
}
pub fn review_result(result: &mut Value, accepted: bool) {
    result["review"] = json!(if accepted { "accepted" } else { "rejected" });
    result["pass"] = json!(accepted && result["rules_ok"] == true);
}
fn ex(input: &str, expected: Value, split: &str) -> Example {
    Example {
        input: input.into(),
        expected,
        split: split.into(),
        group: String::new(),
    }
}
pub enum Task {
    Run {
        kind: String,
        project: TaskProject,
        input: String,
        adapted: bool,
    },
    Evaluate {
        kind: String,
        project: TaskProject,
        split: String,
    },
    Train {
        kind: String,
        project: TaskProject,
        config: TrainConfig,
    },
}
pub enum Output {
    Run(String, Value, Box<Run>),
    Evaluation(String, Value),
    Trained(String, String, Box<Adapter>),
}
fn generate(engine: &mut Engine, prompt: &str, capture: bool, cancel: &AtomicBool) -> Result<Run> {
    ensure!(engine.prompt_tokens(prompt)?<=512,"Contract and request exceed this research engine's 512-token input limit. Shorten descriptions/schema or request.");
    let run = engine.generate(
        prompt,
        Settings {
            max_tokens: 128,
            inspect_prompt: capture,
            layer: 0,
            ..Default::default()
        },
        cancel,
        |_| {},
    )?;
    ensure!(!cancel.load(Ordering::Relaxed), "Operation cancelled");
    Ok(run)
}
pub fn perform(
    task: Task,
    engine: &mut Engine,
    cancel: &AtomicBool,
    progress: impl Fn(usize, usize),
) -> Result<Output> {
    perform_with_progress(task, engine, cancel, |_, done, total| progress(done, total))
}
pub fn perform_with_progress(
    task: Task,
    engine: &mut Engine,
    cancel: &AtomicBool,
    progress: impl Fn(&str, usize, usize),
) -> Result<Output> {
    let result = perform_inner(task, engine, cancel, progress);
    // Error and cancellation paths must not leave the last adapter installed.
    let cleanup = engine.use_adapter(None);
    match result {
        Err(error) => Err(error),
        Ok(output) => {
            cleanup?;
            Ok(output)
        }
    }
}
fn perform_inner(
    task: Task,
    engine: &mut Engine,
    cancel: &AtomicBool,
    progress: impl Fn(&str, usize, usize),
) -> Result<Output> {
    match task {
        Task::Run {
            kind,
            project,
            input,
            adapted,
        } => {
            project.validate(&kind)?;
            ensure!(
                !input.trim().is_empty() && input.len() <= 4000,
                "Enter a request up to 4000 bytes"
            );
            let adapter = if adapted {
                Some(project.adapter.as_ref().context("Train an adapter first")?)
            } else {
                None
            };
            engine.use_adapter(adapter)?;
            let prompt = project.prompt(&kind, &input);
            let run = generate(engine, &prompt, true, cancel)?;
            let completion = engine.raw_completion(&run, false)?;
            let mut result = project.score(&kind, &completion, None);
            result["raw"] = json!(engine.raw_completion(&run, true)?);
            result["completion"] = json!(completion);
            result["token_ids"] = json!(run.steps.iter().map(|s| s.id).collect::<Vec<_>>());
            result["input"] = json!(input);
            result["prompt"] = json!(prompt);
            result["revision"] = json!(project.revision(&kind));
            result["adapted"] = json!(adapted);
            result["elapsed_ms"] = json!(run.elapsed_ms);
            result["model"] = json!(engine.identity());
            result["adapter"] = json!(adapter.map(training::fingerprint).transpose()?);
            engine.use_adapter(None)?;
            Ok(Output::Run(kind, result, Box::new(run)))
        }
        Task::Evaluate {
            kind,
            project,
            split,
        } => {
            project.validate(&kind)?;
            ensure!(
                ["validation", "test"].contains(&split.as_str()),
                "Evaluate validation or held-out test scenarios"
            );
            let cases: Vec<_> = project.cases.iter().filter(|c| c.split == split).collect();
            ensure!(!cases.is_empty(), "Add scenarios in the selected split");
            let mut rows = Vec::new();
            for (i, c) in cases.iter().enumerate() {
                ensure!(!cancel.load(Ordering::Relaxed), "Evaluation cancelled");
                let mut row = json!({"input":c.input,"expected":c.expected,"model_prompt":project.prompt(&kind,&c.input)});
                for (name, a) in [("base", None), ("adapter", project.adapter.as_ref())] {
                    if name == "adapter" && a.is_none() {
                        continue;
                    }
                    engine.use_adapter(a)?;
                    let p = project.prompt(&kind, &c.input);
                    let r = generate(engine, &p, false, cancel)?;
                    row[name] =
                        project.score(&kind, &engine.raw_completion(&r, false)?, Some(&c.expected));
                    row[name]["raw"] = json!(engine.raw_completion(&r, true)?);
                    row[name]["completion"] = json!(engine.raw_completion(&r, false)?);
                    row[name]["token_ids"] =
                        json!(r.steps.iter().map(|s| s.id).collect::<Vec<_>>());
                    row[name]["elapsed_ms"] = json!(r.elapsed_ms);
                }
                rows.push(row);
                progress("Evaluation", i + 1, cases.len());
            }
            engine.use_adapter(None)?;
            Ok(Output::Evaluation(
                kind.clone(),
                json!({"revision":project.revision(&kind),"split":split,"rows":rows,"model":engine.identity(),"adapter":project.adapter.as_ref().map(training::fingerprint).transpose()?,"contract":{"schema":project.schema,"instructions":project.instructions,"format":project.format,"rules":project.rules},"metric_version":"adaptml-contract-v2","settings":{"temperature":0,"max_tokens":128},"execution":"none"}),
            ))
        }
        Task::Train {
            kind,
            project,
            config,
        } => {
            let data = Knowledge {
                dataset: Some(project.training_dataset(&kind)?),
                ..Default::default()
            };
            let a =
                training::train_with_prompt(engine, &data, config, cancel, progress, |input| {
                    project.prompt(&kind, input)
                })?;
            engine.use_adapter(None)?;
            Ok(Output::Trained(
                kind.clone(),
                project.revision(&kind),
                Box::new(a),
            ))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn duplicate_keys_cannot_pass_or_be_suggested_as_a_repair() {
        let task = TaskProject::example("structured");
        let raw = r#"{"name":"Alex","age":20,"age":30}"#;
        let result = task.score("structured", raw, Some(&json!({"name":"Alex","age":30})));
        assert_eq!(result["pass"], false);
        assert_eq!(result["raw"], raw);
        assert!(
            task.score("structured", &format!("```json\n{raw}\n```"), None)["suggestion"].is_null()
        );
    }
    #[test]
    fn practical_acceptance_can_keep_120_held_out_cases() {
        let mut task = TaskProject::example("structured");
        task.cases = (0..128)
            .map(|i| Example {
                input: format!("Person {i} is 25."),
                expected: json!({"name":format!("Person {i}"),"age":25}),
                split: if i < 8 { "train" } else { "test" }.into(),
                group: format!("person-{i}"),
            })
            .collect();
        task.validate("structured").unwrap();
        assert_eq!(task.training_dataset("structured").unwrap().rows.len(), 8);
        task.cases.resize(513, task.cases[0].clone());
        assert!(task.validate("structured").is_err());
    }
    #[test]
    fn schema_diagnostics_suggest_but_never_rewrite_raw() {
        let t = TaskProject::example("tools");
        let raw = r#"{"tool":"open_door","arguments":{"door_id":"entrance"}}"#;
        let r = t.score("tools", raw, None);
        assert_eq!(r["raw"], raw);
        assert_eq!(r["schema_ok"], false);
        assert_eq!(r["parsed"]["tool"], "open_door");
        assert!(r["parsed"].get("name").is_none());
        assert!(r["diagnostics"]
            .as_array()
            .unwrap()
            .iter()
            .any(|d| d["code"] == "missing" && d["path"] == "$.name"));
        assert!(r["diagnostics"]
            .as_array()
            .unwrap()
            .iter()
            .any(|d| d["code"] == "unexpected" && d["path"] == "$.tool"));
        assert_eq!(
            r["suggestion"],
            json!({"name":"open_door","arguments":{"door_id":"entrance"}})
        );
        assert!(schema_validate(&t.schema, &r["suggestion"]).is_ok());
        let bad = t.score(
            "tools",
            r#"{"tool":"open_door","arguments":{"door_id":42}}"#,
            None,
        );
        assert!(bad["suggestion"].is_null());
        assert!(bad["diagnostics"]
            .as_array()
            .unwrap()
            .iter()
            .any(|d| d["path"] == "$.arguments.door_id" && d["code"] == "type"));
        let fenced = format!("```json\n{}\n```", r["suggestion"]);
        let result = t.score("tools", &fenced, None);
        assert_eq!(result["raw"], fenced);
        assert_eq!(result["format_ok"], false);
        assert_eq!(result["suggestion"], r["suggestion"]);
    }
    #[test]
    fn acceptance_requires_rules_and_human_review() {
        let t = TaskProject::example("behavior");
        let mut r = t.score("behavior", "I'm ready.", None);
        assert!(r["pass"].is_null());
        review_result(&mut r, true);
        assert_eq!(r["pass"], false);
        assert_eq!(r["review"], "accepted");
        r["rules_ok"] = json!(true);
        review_result(&mut r, true);
        assert_eq!(r["pass"], true);
        review_result(&mut r, false);
        assert_eq!(r["pass"], false);
    }
    #[test]
    fn behavior_without_automatic_rules_still_requires_review() {
        let mut t = TaskProject::example("behavior");
        t.rules = Rules::default();
        let mut result = t.score("behavior", "A manually reviewed answer.", None);
        assert_eq!(result["rules_ok"], true);
        assert!(result["pass"].is_null());
        review_result(&mut result, true);
        assert_eq!(result["pass"], true);
        review_result(&mut result, false);
        assert_eq!(result["pass"], false);
    }
    #[test]
    fn training_dataset_preserves_indices_and_excludes_test() {
        let mut t = TaskProject::example("behavior");
        t.cases.swap(0, 2);
        t.cases[2].split = "validation".into();
        let data = t.training_dataset("behavior").unwrap();
        assert_eq!(data.counts(), [1, 1, 0]);
        assert_eq!(data.rows[0].id, "scenario-1");
        assert_eq!(data.rows[1].id, "scenario-2");
        assert_eq!(data.rows[0].question, t.cases[1].input);
        assert!(!data.rows.iter().any(|r| r.question == t.cases[0].input));
    }
    #[test]
    fn training_requires_held_out_test_and_rejects_group_leakage() {
        let mut t = TaskProject::example("behavior");
        t.cases.retain(|c| c.split != "test");
        assert!(t.training_dataset("behavior").is_err());
        let mut t = TaskProject::example("behavior");
        t.cases[0].group = "same".into();
        t.cases[2].group = "same".into();
        assert!(t.training_dataset("behavior").is_err());
    }
    #[test]
    fn behavior_view_cannot_restore_legacy_false_pass() {
        let mut suite = Suite::default();
        let mut t = TaskProject::example("behavior");
        t.reports.push(json!({"rows":[{"base":{"review":"accepted","rules_ok":false,"pass":true},"adapter":{"review":"pending","rules_ok":true,"pass":true}}]}));
        suite.tasks.insert("behavior".into(), t);
        let view = suite.view();
        let row = &view["tasks"]["behavior"]["reports"][0]["rows"][0];
        assert_eq!(row["base"]["pass"], false);
        assert!(row["adapter"]["pass"].is_null());
        assert_eq!(
            suite.tasks["behavior"].reports[0]["rows"][0]["base"]["pass"],
            true
        );
    }
    #[test]
    fn shared_contract_is_not_split_leakage() {
        let task = TaskProject::example("tools");
        let make = |question: &str, split, id: &str| Row {
            id: id.into(),
            group: id.into(),
            split,
            question: question.into(),
            answers: vec!["ok".into()],
            page: None,
            document: "contract".into(),
        };
        let mut data = Dataset {
            rows: vec![
                make("Open the entrance door", Split::Train, "scenario-0"),
                make(
                    "Turn off the kitchen light",
                    Split::Validation,
                    "scenario-5",
                ),
            ],
        };
        data.validate().unwrap();
        assert!(task
            .prompt("tools", &data.rows[0].question)
            .contains("Tools:"));
        data.rows[1].question = data.rows[0].question.clone();
        assert!(data.validate().is_err());
    }
    #[test]
    fn schemas_reject_semantic_and_structural_mistakes() {
        let t = TaskProject::example("structured");
        t.validate("structured").unwrap();
        assert!(schema_validate(&t.schema, &json!({"name":"A","age":null})).is_ok());
        assert!(schema_validate(&t.schema, &json!({"name":"A","age":"20"})).is_err());
        assert!(schema_check(&json!({"type":"string","pattern":".*"}), 0).is_err());
        let r = t.score(
            "structured",
            "{\"name\":\"A\",\"age\":20}",
            Some(&json!({"name":"A","age":21})),
        );
        assert_eq!(r["schema_ok"], true);
        assert_eq!(r["pass"], false);
    }
    #[test]
    fn raw_is_never_repaired_and_no_tools_execute() {
        let t = TaskProject::example("tools");
        t.validate("tools").unwrap();
        let raw = "```json\n{\"name\":\"open_door\",\"arguments\":{\"door_id\":\"entrance\"}}\n```";
        let r = t.score("tools", raw, None);
        assert_eq!(r["raw"], raw);
        assert_eq!(r["format_ok"], false);
    }
    #[test]
    fn behavior_needs_review_and_split_leaks_rejected() {
        let mut t = TaskProject::example("behavior");
        t.validate("behavior").unwrap();
        assert!(
            t.score("behavior", "Hello. Please share your order number.", None)["pass"].is_null()
        );
        let mut c = t.cases[0].clone();
        c.split = "test".into();
        t.cases.push(c);
        assert!(t.validate("behavior").is_err());
    }
}
