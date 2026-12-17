//! The flags every pie daemon binary takes, and the optional explicit config
//! file they name (`-c / --config <path>`).
//!
//! Pie never auto-loads implicit config files from home directories or
//! environment variables. Configuration comes strictly from explicit CLI flags
//! and `--config <path>`.

use std::path::PathBuf;

#[derive(clap::Args, Clone, Debug)]
pub struct GlobalArgs {
    #[arg(short = 'c', long, value_name = "PATH")]
    pub config: Option<PathBuf>,
    #[arg(long, value_name = "LEVEL", default_value = "info")]
    pub log_level: String,
    #[arg(long, value_name = "ADDR")]
    pub metrics_listen: Option<String>,
}

/// The flags that name what a serving daemon serves: the architecture, its
/// arguments, the weights, and the driver at `/`.
#[derive(clap::Args, Clone, Debug, Default)]
pub struct ModelArgs {
    /// The architecture serving the weights: a model file (`<family>.poem`,
    /// one of `share/pie/models`) or a path to one, as `[model] arch`.
    #[arg(long, value_name = "FILE|PATH")]
    pub arch: Option<String>,

    /// One of the architecture's arguments (`-a size=4b`), as `[model] args`
    /// states it: a TOML scalar, else the text as written. Repeatable.
    #[arg(short = 'a', long = "arg", value_name = "KEY=VAL")]
    pub args: Vec<String>,

    /// The `.zt` artifact served, as `ztensor import` wrote it, as `[model]
    /// weights`. Optional where `--config <path>` states it, or a worker
    /// `--join`s a mesh.
    #[arg(long, value_name = "PATH")]
    pub weights: Option<String>,

    /// The driver that answers every HTTP path but `/_pie/*`: shorthand for
    /// the route `/` (`[routes] "/" = "chatml.wasm"`), by its file among the
    /// install's drivers or by path (`./my_driver.wasm`).
    /// With no route, those paths answer 404.
    #[arg(long, value_name = "FILE|PATH")]
    pub driver: Option<String>,
}

impl Default for GlobalArgs {
    fn default() -> Self {
        Self {
            config: None,
            log_level: "info".to_string(),
            metrics_listen: None,
        }
    }
}

/// Returns the explicitly configured TOML file (`--config`), or `None` when not set.
#[must_use]
pub fn config_path(global: &GlobalArgs) -> Option<PathBuf> {
    global.config.clone()
}

/// Reads the explicitly named config file (`--config`), or returns empty text
/// when booting purely from CLI flags.
pub fn read_config(global: &GlobalArgs) -> anyhow::Result<(String, Option<PathBuf>)> {
    let Some(path) = config_path(global) else {
        return Ok((String::new(), None));
    };
    let text = anyhow::Context::with_context(std::fs::read_to_string(&path), || {
        format!("reading --config {}", path.display())
    })?;
    Ok((text, Some(path)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use clap::Parser;

    #[derive(Parser)]
    struct TestCli {
        #[command(flatten)]
        global: GlobalArgs,
        #[arg(long)]
        listen: Option<String>,
    }

    #[test]
    fn default_matches_clap_default_log_level() {
        assert_eq!(GlobalArgs::default().log_level, "info");
    }

    #[test]
    fn the_global_flags_flatten_beside_a_binarys_own() {
        let cli = TestCli::try_parse_from(["bin", "--listen", "1.2.3.4:5"]).unwrap();
        assert_eq!(cli.global.log_level, "info");
        assert_eq!(cli.global.config, None);
        assert_eq!(cli.listen.as_deref(), Some("1.2.3.4:5"));

        let cli = TestCli::try_parse_from([
            "bin",
            "-c",
            "/tmp/x.toml",
            "--log-level",
            "debug",
            "--metrics-listen",
            "0.0.0.0:9",
        ])
        .unwrap();
        assert_eq!(
            cli.global.config.as_deref(),
            Some(std::path::Path::new("/tmp/x.toml"))
        );
        assert_eq!(cli.global.log_level, "debug");
        assert_eq!(cli.global.metrics_listen.as_deref(), Some("0.0.0.0:9"));
        assert_eq!(config_path(&cli.global), Some(PathBuf::from("/tmp/x.toml")));
    }
}
