//! The flags every pie binary takes, and the optional explicit config file they name.
//!
//! `Origin::Default` is retired (Phase 3e): Pie never auto-loads
//! `$PIE_HOME/config.toml`. Configuration comes strictly from explicit CLI
//! flags, `--config <path>`, or `$PIE_CONFIG`.

use std::path::PathBuf;

#[derive(clap::Args, Clone, Debug)]
pub struct GlobalArgs {
    #[arg(short = 'c', long, value_name = "PATH")]
    pub config: Option<String>,
    #[arg(long, value_name = "LEVEL", default_value = "info")]
    pub log_level: String,
    #[arg(long, value_name = "ADDR")]
    pub metrics_listen: Option<String>,
}

/// Where an explicit config path came from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Origin {
    Flag,
    Env,
}

impl Origin {
    pub fn describe(self) -> &'static str {
        match self {
            Self::Flag => "--config flag",
            Self::Env => "$PIE_CONFIG",
        }
    }
}

/// Returns the explicitly configured TOML file (`--config`, else `$PIE_CONFIG`),
/// or `None` when neither was set.
pub fn config_path(global: &GlobalArgs) -> Option<(PathBuf, Origin)> {
    if let Some(flag) = global.config.as_deref() {
        return Some((PathBuf::from(flag), Origin::Flag));
    }
    if let Ok(env) = std::env::var("PIE_CONFIG")
        && !env.trim().is_empty()
    {
        return Some((PathBuf::from(env), Origin::Env));
    }
    None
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
        assert_eq!(cli.global.config.as_deref(), Some("/tmp/x.toml"));
        assert_eq!(cli.global.log_level, "debug");
        assert_eq!(cli.global.metrics_listen.as_deref(), Some("0.0.0.0:9"));
        assert_eq!(
            config_path(&cli.global),
            Some((PathBuf::from("/tmp/x.toml"), Origin::Flag))
        );
    }
}
