//! Compile and validate the shaders offline, so shader errors are caught by
//! `cargo test` instead of at runtime.

fn validate(module: &naga::Module, name: &str) {
    let mut v = naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::default(),
    );
    if let Err(e) = v.validate(module) {
        panic!("{name} failed validation: {e:?}");
    }
}

#[test]
fn universe_frag_compiles() {
    let src = include_str!("../shaders/universe.frag");
    let mut frontend = naga::front::glsl::Frontend::default();
    let options = naga::front::glsl::Options::from(naga::ShaderStage::Fragment);
    let module = match frontend.parse(&options, src) {
        Ok(m) => m,
        Err(e) => panic!("{}", e.emit_to_string(src)),
    };
    validate(&module, "universe.frag");
}

#[test]
fn composite_wgsl_compiles() {
    let src = include_str!("../shaders/composite.wgsl");
    let module = match naga::front::wgsl::parse_str(src) {
        Ok(m) => m,
        Err(e) => panic!("{}", e.emit_to_string(src)),
    };
    validate(&module, "composite.wgsl");
}
