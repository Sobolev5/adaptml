fn main() {
    println!("cargo:rerun-if-changed=assets/adaptml.ico");
    println!("cargo:rerun-if-changed=assets/adaptml.rc");
    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("windows") {
        let output =
            std::path::PathBuf::from(std::env::var_os("OUT_DIR").unwrap()).join("adaptml.res");
        let status = std::process::Command::new("rc.exe")
            .arg("/nologo")
            .arg("/fo")
            .arg(&output)
            .arg("assets/adaptml.rc")
            .status()
            .expect("Windows SDK resource compiler is required");
        assert!(status.success(), "Failed to compile AdaptML icon resource");
        println!("cargo:rustc-link-arg-bin=adaptml={}", output.display());
    }
}
