//! `sky_mac` CLI launching the `CodexComputerUseIPC-5` Unix domain socket server
//! and (on macOS) the main-thread AppKit floating liquid-glass virtual cursor overlay.

use std::path::PathBuf;
#[cfg(unix)]
use std::sync::Arc;

use anyhow::{Context, Result};
use clap::Parser;
use sky_mac::{ENV_NATIVE_PIPE_PATH, SkyMacDaemonConfig, resolve_socket_path};
#[cfg(unix)]
use sky_mac::{
    IPC_PROTOCOL_VERSION, MacCursorHandle, MacCursorMode, MockMacBackend, NativeMacBackend,
    SkyMacDaemon, mac_cursor_mode, run_macos_cursor_loop,
};
#[cfg(unix)]
use tokio::sync::watch;
use tracing_subscriber::EnvFilter;

#[derive(Debug, Parser)]
#[command(
    name = "sky_mac",
    version,
    about = "1:1 Rust port of macOS Codex Computer Use (SkyComputerUseService)"
)]
struct Cli {
    /// Unix socket path to listen on (defaults to SKY_CUA_SERVICE_NATIVE_PIPE_PATH or macOS Group Container path).
    #[arg(long, env = ENV_NATIVE_PIPE_PATH)]
    socket: Option<PathBuf>,

    /// Allow automating normally forbidden targets (e.g. password managers, Screen Continuity).
    #[arg(long, default_value_t = false)]
    allow_forbidden_targets: bool,

    /// Run using the cross-platform in-memory mock backend (useful for testing on Linux).
    #[arg(long, default_value_t = false)]
    mock: bool,
}

#[cfg(unix)]
async fn serve_ipc(
    socket_path: PathBuf,
    config: SkyMacDaemonConfig,
    mock: bool,
    cursor: Option<MacCursorHandle>,
) -> Result<()> {
    let server = sky_mac::IpcServer::bind(&socket_path).with_context(|| {
        format!(
            "Failed binding {IPC_PROTOCOL_VERSION} Unix socket at '{}'",
            socket_path.display()
        )
    })?;

    tracing::info!(
        protocol = IPC_PROTOCOL_VERSION,
        socket = %server.socket_path().display(),
        allow_forbidden_targets = config.allow_forbidden_targets,
        mock,
        virtual_cursor = cursor.is_some(),
        "sky_mac daemon listening"
    );

    let (shutdown_tx, shutdown_rx) = watch::channel(false);
    let cursor_for_sig = cursor.clone();
    tokio::spawn(async move {
        let mut sigterm =
            tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate()).ok();
        tokio::select! {
            _ = tokio::signal::ctrl_c() => {}
            _ = async {
                if let Some(ref mut s) = sigterm {
                    let _ = s.recv().await;
                } else {
                    std::future::pending::<()>().await;
                }
            } => {}
        }
        tracing::info!("Received shutdown signal; stopping sky_mac daemon");
        let _ = shutdown_tx.send(true);
        if let Some(c) = cursor_for_sig {
            c.shutdown();
        }
    });

    let res = if mock {
        let daemon = Arc::new(SkyMacDaemon::new(
            Arc::new(MockMacBackend::with_default_apps()),
            config,
        ));
        server.serve(daemon, shutdown_rx).await
    } else {
        let backend = match cursor.clone() {
            Some(c) => NativeMacBackend::with_cursor(c),
            None => NativeMacBackend::new(),
        };
        let daemon = Arc::new(SkyMacDaemon::new(Arc::new(backend), config));
        server.serve(daemon, shutdown_rx).await
    };

    if let Some(c) = cursor {
        c.shutdown();
    }

    res.map_err(Into::into)
}

fn main() -> Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(
            EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("info")),
        )
        .with_writer(std::io::stderr)
        .init();

    let cli = Cli::parse();

    let socket_path = match cli.socket {
        Some(path) => path,
        None => resolve_socket_path().context("Failed resolving default macOS IPC socket path")?,
    };

    let config = SkyMacDaemonConfig {
        allow_forbidden_targets: cli.allow_forbidden_targets,
        ..SkyMacDaemonConfig::default()
    };

    #[cfg(not(unix))]
    {
        let _ = (socket_path, config, cli.mock);
        anyhow::bail!("sky_mac Unix domain socket server requires a Unix platform");
    }

    #[cfg(unix)]
    {
        let cursor_mode = if cli.mock {
            MacCursorMode::Disabled
        } else {
            mac_cursor_mode()
        };

        if cfg!(target_os = "macos") && cursor_mode != MacCursorMode::Disabled {
            // AppKit NSApplication/NSWindow MUST run on the main thread; run Tokio IPC
            // server on a dedicated background thread and drive the liquid-glass overlay here.
            let (cursor_handle, cursor_rx) = MacCursorHandle::channel(cursor_mode);
            let ipc_cursor = cursor_handle.clone();
            let ipc_thread = std::thread::Builder::new()
                .name("sky-mac-ipc".to_string())
                .spawn(move || -> Result<()> {
                    let rt = tokio::runtime::Builder::new_multi_thread()
                        .enable_all()
                        .build()
                        .context("Failed building Tokio runtime")?;
                    let res = rt.block_on(serve_ipc(
                        socket_path,
                        config,
                        cli.mock,
                        Some(ipc_cursor),
                    ));
                    cursor_handle.shutdown();
                    res
                })
                .context("Failed spawning sky-mac-ipc thread")?;

            run_macos_cursor_loop(cursor_rx, cursor_mode);

            ipc_thread
                .join()
                .map_err(|_| anyhow::anyhow!("sky-mac-ipc thread panicked"))??;
            Ok(())
        } else {
            let rt = tokio::runtime::Builder::new_multi_thread()
                .enable_all()
                .build()
                .context("Failed building Tokio runtime")?;
            rt.block_on(serve_ipc(socket_path, config, cli.mock, None))
        }
    }
}
