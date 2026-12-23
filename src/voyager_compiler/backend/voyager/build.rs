use protox::prost::Message;
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let schema = "../../codegen/voyager_ir.proto";
    println!("cargo:rerun-if-changed={schema}");
    let files = protox::compile([schema], ["../../codegen"])?;
    let output = std::path::PathBuf::from(std::env::var_os("OUT_DIR").unwrap());
    std::fs::write(output.join("voyager.bin"), files.encode_to_vec())?;
    prost_build::Config::new()
        .btree_map(["."])
        .compile_fds(files)?;
    Ok(())
}
