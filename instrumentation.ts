export async function register() {
  if (process.env.NEXT_RUNTIME === "nodejs") {
    const { installPeerAddressCapture } = await import("./lib/client-ip");
    installPeerAddressCapture();
  }
}
