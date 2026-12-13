mod cli_main_impl;

fn main() -> cli_main_impl::Result<()> {
    // Strict multi-hart runs can produce large per-provider traces. Keep
    // enough stack on Tokio workers for their post-processing and artifact
    // serialization; the default 2 MiB stack can abort the runner after both
    // providers have already completed successfully.
    tokio::runtime::Builder::new_multi_thread()
        .thread_stack_size(8 * 1024 * 1024)
        .enable_all()
        .build()
        .expect("failed to build Tokio runtime")
        .block_on(async { cli_main_impl::CliApp.run().await })
}
