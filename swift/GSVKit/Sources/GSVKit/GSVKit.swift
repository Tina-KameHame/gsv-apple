@_exported import GSVAudio
@_exported import GSVRuntime

/// Namespace metadata for the immutable GSVKit base runtime and audio SDK.
public enum GSVKitInfo: Sendable {
    /// Semantic runtime version string checked against `bundle_manifest.json`'s `requires_runtime`.
    public static let runtimeVersion: String = "0.1.2"
}
