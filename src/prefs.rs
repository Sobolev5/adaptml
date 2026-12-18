use anyhow::{ensure, Context, Result};
use rusqlite::{params, Connection, OptionalExtension};
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};

#[derive(Clone, Debug, Default, PartialEq, Deserialize, Serialize)]
#[serde(default)]
pub struct Layout {
    pub research_layout_version: u8,
    pub left: Option<u16>,
    pub right: Option<u16>,
    pub workflow: Option<u16>,
    pub dock: Option<u16>,
    pub python_sidebar_width: Option<u16>,
    pub python_log_height: Option<u16>,
    pub prompt_height: Option<u16>,
    pub tokens_height: Option<u16>,
    pub inspector_left: bool,
    pub dock_top: bool,
    pub activation_first: bool,
    pub center_side_by_side: bool,
    pub experiments_first: bool,
    pub inspector_visible: bool,
    pub explorer_hidden: bool,
    pub dock_visible: bool,
    pub tree_hidden: bool,
    pub runs_hidden: bool,
    pub prompt_hidden: bool,
    pub tokens_hidden: bool,
    pub activation_hidden: bool,
}

impl Layout {
    pub fn validate(&self) -> Result<()> {
        ensure!(
            self.left.is_none_or(|v| (120..=520).contains(&v))
                && self.right.is_none_or(|v| (180..=580).contains(&v))
                && self.workflow.is_none_or(|v| (255..=580).contains(&v))
                && self.dock.is_none_or(|v| (45..=540).contains(&v))
                && self.prompt_height.is_none_or(|v| (42..=480).contains(&v))
                && self.tokens_height.is_none_or(|v| (38..=470).contains(&v)),
            "Размер панели вне допустимого диапазона"
        );
        Ok(())
    }
}

pub struct Preferences {
    path: PathBuf,
    db: Connection,
}

impl Preferences {
    pub fn open() -> Result<Self> {
        // A bundled preview can keep its layout and recovery separate from the installed app.
        if let Ok(exe) = std::env::current_exe() {
            if let Some(parent) = exe.parent() {
                let portable = parent.join("portable-data");
                if portable.is_dir() {
                    return Self::open_in(portable);
                }
            }
        }
        let local = std::env::var_os("LOCALAPPDATA")
            .map(PathBuf::from)
            .or_else(|| std::env::var_os("XDG_DATA_HOME").map(PathBuf::from))
            .or_else(|| std::env::var_os("HOME").map(|p| PathBuf::from(p).join(".local/share")))
            .context("Нет системной папки для метаданных AdaptML")?;
        Self::open_in(local.join("AdaptML"))
    }

    fn open_in(path: PathBuf) -> Result<Self> {
        std::fs::create_dir_all(&path)?;
        let db = Connection::open(path.join("workspaces.sqlite3"))?;
        db.busy_timeout(std::time::Duration::from_millis(300))?;
        db.execute_batch(
            "CREATE TABLE IF NOT EXISTS preferences (
                name TEXT PRIMARY KEY NOT NULL, value TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS recent_workspaces (
                path TEXT PRIMARY KEY NOT NULL, opened INTEGER NOT NULL
            );",
        )?;
        Ok(Self { path, db })
    }

    pub fn layout(&self) -> Result<Layout> {
        let value = self
            .read("layout")?
            .map(|v| serde_json::from_str::<Layout>(&v))
            .transpose()?
            .unwrap_or_default();
        value.validate()?;
        Ok(value)
    }

    pub fn save_layout(&self, layout: &Layout) -> Result<()> {
        layout.validate()?;
        self.write("layout", &serde_json::to_string(layout)?)
    }

    pub fn draft(&self) -> Result<Option<String>> {
        self.read("draft")
    }

    pub fn language(&self) -> Result<String> {
        Ok(self
            .read("language")?
            .filter(|s| s == "ru" || s == "en")
            .unwrap_or_else(|| "en".into()))
    }
    pub fn save_language(&self, language: &str) -> Result<()> {
        ensure!(
            language == "ru" || language == "en",
            "Unsupported interface language"
        );
        self.write("language", language)
    }

    pub fn save_draft(&self, prompt: &str) -> Result<()> {
        ensure!(prompt.len() <= 65_536, "Промпт больше 64 КБ");
        self.write("draft", prompt)
    }

    pub fn recent(&self) -> Result<Vec<PathBuf>> {
        let mut query = self.db.prepare(
            "SELECT path FROM recent_workspaces ORDER BY opened DESC, rowid DESC LIMIT 10",
        )?;
        let paths = query.query_map([], |row| row.get::<_, String>(0).map(PathBuf::from))?;
        Ok(paths.collect::<rusqlite::Result<Vec<_>>>()?)
    }

    pub fn mark_workspace(&self, path: &Path) -> Result<()> {
        let canonical = path.canonicalize()?;
        let path = canonical
            .to_str()
            .context("Имя файла не представимо в UTF-8")?;
        self.db.execute("INSERT OR REPLACE INTO recent_workspaces(path,opened) VALUES(?1, strftime('%s','now'))",params![path])?;
        self.db.execute(
            "DELETE FROM recent_workspaces WHERE rowid NOT IN
            (SELECT rowid FROM recent_workspaces ORDER BY opened DESC, rowid DESC LIMIT 10)",
            [],
        )?;
        Ok(())
    }

    pub fn recovery_path(&self) -> PathBuf {
        self.path.join("recovery.aml")
    }

    pub fn recovery_source(&self) -> PathBuf {
        let current = self.recovery_path();
        if current.is_file() {
            current
        } else {
            self.path.join("recovery.mlb")
        }
    }

    fn read(&self, key: &str) -> Result<Option<String>> {
        Ok(self
            .db
            .query_row(
                "SELECT value FROM preferences WHERE name=?1",
                params![key],
                |row| row.get(0),
            )
            .optional()?)
    }

    fn write(&self, key: &str, value: &str) -> Result<()> {
        self.db.execute(
            "INSERT OR REPLACE INTO preferences(name,value) VALUES(?1,?2)",
            params![key, value],
        )?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn layout_draft_and_recent_survive_reopening() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let prefs = Preferences::open_in(dir.path().to_owned())?;
        let workspace = dir.path().join("experiment.mlb");
        std::fs::write(&workspace, [])?;
        prefs.mark_workspace(&workspace)?;
        prefs.mark_workspace(&workspace)?;
        prefs.save_draft("Привет, мир")?;
        let layout = Layout {
            research_layout_version: 1,
            inspector_left: true,
            dock_top: true,
            activation_first: true,
            center_side_by_side: true,
            experiments_first: true,
            right: Some(280),
            workflow: Some(330),
            dock: Some(160),
            prompt_height: Some(130),
            tokens_height: Some(140),
            runs_hidden: true,
            prompt_hidden: true,
            ..Layout::default()
        };
        assert_eq!(
            serde_json::from_str::<Layout>(r#"{"left":190,"dock":64}"#)?,
            Layout {
                left: Some(190),
                dock: Some(64),
                ..Layout::default()
            }
        );
        assert!(Layout {
            prompt_height: Some(541),
            ..Layout::default()
        }
        .validate()
        .is_err());
        prefs.save_layout(&layout)?;
        prefs.save_language("ru")?;
        assert!(prefs.save_language("invalid").is_err());
        drop(prefs);
        let reopened = Preferences::open_in(dir.path().to_owned())?;
        assert_eq!(reopened.layout()?, layout);
        assert_eq!(reopened.language()?, "ru");
        assert_eq!(reopened.recent()?, [workspace.canonicalize()?]);
        assert_eq!(reopened.draft()?.as_deref(), Some("Привет, мир"));
        Ok(())
    }
}
