import Foundation

/// Cross-backend TTS cache root.
///
/// Mirrors the cache root previously exposed by the now-removed
/// `TtsModels.cacheDirectoryURL()` so callers (currently `G2PModel` and
/// `MultilingualG2PModel`) can still resolve
/// `~/.cache/fluidaudio/Models/<repo>/` paths without depending on a
/// backend-specific manager.
///
/// macOS resolves to `~/.cache/fluidaudio`; other platforms use the
/// application-support directory under `fluidaudio/`.
///
/// On iOS/iPadOS this deliberately avoids `.cachesDirectory`: `Library/Caches`
/// is reclaimable by the system under disk pressure, so models (hundreds of MB)
/// could be silently purged while backgrounded and require a full re-download.
/// `.applicationSupportDirectory` is the recommended location for re-obtainable
/// but expensive-to-replace data, matching the ASR side.
public enum TtsCacheDirectory {
    private final class OverrideState: @unchecked Sendable {
        let lock = NSLock()
        var directory: URL?
    }
    private static let overrideState = OverrideState()

    /// Opt-in TTS storage injection. The nil default preserves platform storage.
    /// Configure before loading TTS models; switching a live shared G2P cache is rejected.
    /// This hook does not affect ASR or DownloadUtils' default cache root.
    public static func setRootDirectoryOverride(_ directory: URL) throws {
        guard directory.isFileURL, directory.path.hasPrefix("/") else {
            throw TTSError.processingFailed("TTS cache override must be an absolute file directory")
        }
        let canonical = directory.resolvingSymlinksInPath()
        overrideState.lock.lock()
        defer { overrideState.lock.unlock() }
        if let previous = overrideState.directory, previous.path != canonical.path {
            throw TTSError.processingFailed("TTS cache override cannot change after configuration")
        }
        overrideState.directory = canonical
    }

    /// Ensures the platform-appropriate cache root exists and returns it.
    public static func ensure() throws -> URL {
        overrideState.lock.lock()
        let overridden = overrideState.directory
        overrideState.lock.unlock()
        if let overridden {
            try FileManager.default.createDirectory(at: overridden, withIntermediateDirectories: true)
            return overridden
        }
        let base: URL
        #if os(macOS)
        base = FileManager.default.homeDirectoryForCurrentUser
            .appendingPathComponent(".cache")
        #else
        guard
            let first = FileManager.default.urls(
                for: .applicationSupportDirectory, in: .userDomainMask
            ).first
        else {
            throw TTSError.processingFailed("Failed to locate application support directory")
        }
        base = first
        #endif

        let cacheDirectory = base.appendingPathComponent("fluidaudio")
        if !FileManager.default.fileExists(atPath: cacheDirectory.path) {
            try FileManager.default.createDirectory(
                at: cacheDirectory, withIntermediateDirectories: true)
        }
        return cacheDirectory
    }
}
