//! Package the two reviewed starter workflows using the application's AML writer.
use adaptml::{
    home,
    knowledge::{Document, Knowledge},
    workspace,
};
use anyhow::{Context, Result};
use std::path::PathBuf;

fn main() -> Result<()> {
    let output = PathBuf::from(
        std::env::args_os()
            .nth(1)
            .context("Supply the projects output directory")?,
    );
    std::fs::create_dir_all(&output)?;

    let mut vacuum = Knowledge::vacuum_manual()?;
    vacuum.name = "Vacuum manual · AeroMini PDF".into();
    vacuum.goal = "Answer questions using the embedded AeroMini PDF and cite its page. AeroMini is a fictional product used for this reproducible example. Compare Base + RAG with LoRA + RAG after training; no trained adapter or benchmark results are preloaded.".into();
    vacuum.validate_references(
        vacuum
            .dataset
            .as_ref()
            .context("Missing manual questions")?,
    )?;
    let vacuum_path = output.join("Vacuum-Manual.aml");
    workspace::save_project(
        &vacuum_path,
        &[None, None],
        None,
        true,
        "Что означает код F3 у пылесоса AeroMini?",
        &[],
        Some(&vacuum),
    )?;
    let reopened = workspace::load(&vacuum_path, 24, 896)?
        .knowledge
        .context("Missing vacuum project")?;
    anyhow::ensure!(
        reopened.documents[0].original == vacuum.documents[0].original,
        "PDF changed during packaging"
    );
    anyhow::ensure!(
        reopened.dataset.as_ref().unwrap().rows.len()
            == vacuum.dataset.as_ref().unwrap().rows.len(),
        "Questions missing"
    );

    let mut house = Knowledge::smart_home();
    house.name = "Smart home · Tool Studio".into();
    house.goal = "Let Qwen choose a function, review its arguments and execute it in Simulation. Import Python functions for Connected mode. Evaluate held-out requests before optional LoRA or QLoRA training.".into();
    house.import(Document::parse(
        "Smart-Home.txt",
        include_bytes!("../assets/smart-home-reference.txt"),
    )?)?;
    let home_path = output.join("Smart-Home.aml");
    workspace::save_project(
        &home_path,
        &[None, None],
        None,
        true,
        "Выключи свет на кухне",
        &[],
        Some(&house),
    )?;
    let reopened = workspace::load(&home_path, 24, 896)?
        .knowledge
        .context("Missing home project")?;
    anyhow::ensure!(
        reopened.home == Some(home::State::default()),
        "Initial state changed"
    );
    let assets = reopened.home_assets.context("Missing tool assets")?;
    anyhow::ensure!(
        assets.tools == home::TOOLS_JSON.as_bytes() && assets.script == home::SCRIPT.as_bytes(),
        "Tool assets changed"
    );

    println!(
        "Created and reopened {} ({} questions) and {}",
        vacuum_path.display(),
        vacuum.dataset.unwrap().rows.len(),
        home_path.display()
    );
    Ok(())
}
