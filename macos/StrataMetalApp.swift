// macos/StrataMetalApp.swift — Native macOS WKWebView shell for Strata-Metal.
// Launches the bundled (or updated) Python stdlib `strata_ui.py` backend on localhost
// and renders the exact same Strata-Metal Web UI inside a native macOS window.
import Cocoa
import Darwin
import Foundation
import WebKit

private func pickFreeLocalPort(preferred: UInt16 = 8090) -> UInt16 {
    func tryBind(_ port: UInt16) -> UInt16? {
        let fd = Darwin.socket(AF_INET, SOCK_STREAM, 0)
        guard fd >= 0 else { return nil }
        defer { Darwin.close(fd) }
        var yes: Int32 = 1
        Darwin.setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &yes, socklen_t(MemoryLayout<Int32>.size))
        var addr = sockaddr_in()
        addr.sin_len = UInt8(MemoryLayout<sockaddr_in>.size)
        addr.sin_family = sa_family_t(AF_INET)
        addr.sin_port = port.bigEndian
        addr.sin_addr = in_addr(s_addr: inet_addr("127.0.0.1"))
        let rc = withUnsafePointer(to: &addr) { ptr in
            ptr.withMemoryRebound(to: sockaddr.self, capacity: 1) {
                Darwin.bind(fd, $0, socklen_t(MemoryLayout<sockaddr_in>.size))
            }
        }
        guard rc == 0 else { return nil }
        var bound = sockaddr_in()
        var len = socklen_t(MemoryLayout<sockaddr_in>.size)
        let grc = withUnsafeMutablePointer(to: &bound) { ptr in
            ptr.withMemoryRebound(to: sockaddr.self, capacity: 1) {
                Darwin.getsockname(fd, $0, &len)
            }
        }
        guard grc == 0 else { return nil }
        return UInt16(bigEndian: bound.sin_port)
    }
    return tryBind(preferred) ?? tryBind(0) ?? preferred
}

private func findWorkingPython3() -> String? {
    let candidates = [
        "/opt/homebrew/bin/python3",
        "/Library/Frameworks/Python.framework/Versions/Current/bin/python3",
        "/usr/local/bin/python3",
        "/usr/bin/python3",
    ]
    let fm = FileManager.default
    for path in candidates {
        guard fm.isExecutableFile(atPath: path) else { continue }
        let proc = Process()
        proc.executableURL = URL(fileURLWithPath: path)
        proc.arguments = ["--version"]
        proc.standardOutput = FileHandle.nullDevice
        proc.standardError = FileHandle.nullDevice
        do {
            try proc.run()
            proc.waitUntilExit()
            if proc.terminationStatus == 0 {
                return path
            }
        } catch {
            continue
        }
    }
    return nil
}

final class AppDelegate: NSObject, NSApplicationDelegate, WKNavigationDelegate {
    private var window: NSWindow!
    private var webView: WKWebView!
    private var backendProcess: Process?
    private var backendPort: UInt16 = 8090
    private var isShuttingDown = false
    private var logHandle: FileHandle?

    private var bundleResourceDir: URL {
        Bundle.main.resourceURL!.appendingPathComponent("strata-metal", isDirectory: true)
    }

    private var dataDir: URL {
        if let env = ProcessInfo.processInfo.environment["STRATA_METAL_DIR"], !env.isEmpty {
            return URL(fileURLWithPath: (env as NSString).expandingTildeInPath, isDirectory: true)
        }
        let appSup = FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask).first!
        return appSup.appendingPathComponent("Strata-Metal", isDirectory: true)
    }

    private var backendURL: URL {
        URL(string: "http://127.0.0.1:\(backendPort)/")!
    }

    func applicationDidFinishLaunching(_ notification: Notification) {
        setupMenus()
        setupWindow()
        launchBackend()
    }

    func applicationShouldTerminateAfterLastWindowClosed(_ sender: NSApplication) -> Bool {
        return true
    }

    func applicationWillTerminate(_ notification: Notification) {
        stopBackend()
    }

    private func setupMenus() {
        let mainMenu = NSMenu()

        // App menu
        let appItem = NSMenuItem()
        mainMenu.addItem(appItem)
        let appMenu = NSMenu()
        appMenu.addItem(withTitle: "About Strata-Metal", action: #selector(NSApplication.orderFrontStandardAboutPanel(_:)), keyEquivalent: "")
        appMenu.addItem(.separator())
        appMenu.addItem(withTitle: "Reload UI", action: #selector(reloadUI), keyEquivalent: "r")
        appMenu.addItem(withTitle: "Open in Browser", action: #selector(openInBrowser), keyEquivalent: "o")
        appMenu.addItem(withTitle: "Open Data Folder", action: #selector(openDataFolder), keyEquivalent: "")
        appMenu.addItem(.separator())
        appMenu.addItem(withTitle: "Hide Strata-Metal", action: #selector(NSApplication.hide(_:)), keyEquivalent: "h")
        appMenu.addItem(.separator())
        appMenu.addItem(withTitle: "Quit Strata-Metal", action: #selector(NSApplication.terminate(_:)), keyEquivalent: "q")
        appItem.submenu = appMenu

        // Edit menu (enables Cmd+C/V/X/A/Z in textareas and inputs)
        let editItem = NSMenuItem()
        mainMenu.addItem(editItem)
        let editMenu = NSMenu(title: "Edit")
        editMenu.addItem(withTitle: "Undo", action: Selector(("undo:")), keyEquivalent: "z")
        editMenu.addItem(withTitle: "Redo", action: Selector(("redo:")), keyEquivalent: "Z")
        editMenu.addItem(.separator())
        editMenu.addItem(withTitle: "Cut", action: #selector(NSText.cut(_:)), keyEquivalent: "x")
        editMenu.addItem(withTitle: "Copy", action: #selector(NSText.copy(_:)), keyEquivalent: "c")
        editMenu.addItem(withTitle: "Paste", action: #selector(NSText.paste(_:)), keyEquivalent: "v")
        editMenu.addItem(withTitle: "Select All", action: #selector(NSText.selectAll(_:)), keyEquivalent: "a")
        editItem.submenu = editMenu

        // Window menu
        let winItem = NSMenuItem()
        mainMenu.addItem(winItem)
        let winMenu = NSMenu(title: "Window")
        winMenu.addItem(withTitle: "Minimize", action: #selector(NSWindow.performMiniaturize(_:)), keyEquivalent: "m")
        winMenu.addItem(withTitle: "Zoom", action: #selector(NSWindow.performZoom(_:)), keyEquivalent: "")
        winItem.submenu = winMenu
        NSApp.windowsMenu = winMenu

        NSApp.mainMenu = mainMenu
    }

    private func setupWindow() {
        let initialSize = NSSize(width: 1380, height: 900)
        window = NSWindow(
            contentRect: NSRect(origin: .zero, size: initialSize),
            styleMask: [.titled, .closable, .miniaturizable, .resizable, .fullSizeContentView],
            backing: .buffered,
            defer: false
        )
        window.title = "Strata-Metal"
        window.titleVisibility = .visible
        window.appearance = NSAppearance(named: .darkAqua)
        window.backgroundColor = NSColor(srgbRed: 0.035, green: 0.043, blue: 0.063, alpha: 1.0)
        window.minSize = NSSize(width: 960, height: 640)
        window.center()

        let cfg = WKWebViewConfiguration()
        cfg.websiteDataStore = WKWebsiteDataStore.default()
        webView = WKWebView(frame: window.contentView!.bounds, configuration: cfg)
        webView.autoresizingMask = [.width, .height]
        webView.navigationDelegate = self
        webView.setValue(false, forKey: "drawsBackground")

        let splash = """
        <!doctype html><html><body style="margin:0;background:#090b10;color:#8494ad;
        font:14px system-ui,-apple-system,sans-serif;display:flex;align-items:center;
        justify-content:center;height:100vh;">Starting Strata-Metal…</body></html>
        """
        webView.loadHTMLString(splash, baseURL: nil)

        window.contentView = webView
        window.makeKeyAndOrderFront(nil)
        NSApp.activate(ignoringOtherApps: true)
    }

    private func showFatalAlert(title: String, message: String) {
        let alert = NSAlert()
        alert.alertStyle = .critical
        alert.messageText = title
        alert.informativeText = message
        alert.addButton(withTitle: "Quit")
        alert.runModal()
        NSApp.terminate(nil)
    }

    private func launchBackend() {
        guard let pythonPath = findWorkingPython3() else {
            showFatalAlert(
                title: "Python 3 Required",
                message: "Strata-Metal needs Python 3 to run its local control backend.\nInstall it via Homebrew (`brew install python`) or python.org, then relaunch."
            )
            return
        }

        let fm = FileManager.default
        do {
            try fm.createDirectory(at: dataDir, withIntermediateDirectories: true)
        } catch {
            showFatalAlert(title: "Storage Error", message: "Could not create \(dataDir.path): \(error.localizedDescription)")
            return
        }

        let updatedUI = dataDir.appendingPathComponent("ui/strata_ui.py")
        let bundledUI = bundleResourceDir.appendingPathComponent("ui/strata_ui.py")
        let uiScript = fm.fileExists(atPath: updatedUI.path) ? updatedUI : bundledUI
        guard fm.fileExists(atPath: uiScript.path) else {
            showFatalAlert(title: "Missing UI Backend", message: "Could not find strata_ui.py inside app bundle or data folder.")
            return
        }

        backendPort = pickFreeLocalPort(preferred: 8090)

        let logURL = URL(fileURLWithPath: "/tmp/strata-metal-app.log")
        fm.createFile(atPath: logURL.path, contents: nil)
        logHandle = try? FileHandle(forWritingTo: logURL)

        let proc = Process()
        proc.executableURL = URL(fileURLWithPath: pythonPath)
        proc.arguments = [
            uiScript.path,
            "--strata-dir", dataDir.path,
            "--bundle-dir", bundleResourceDir.path,
            "--ui-port", String(backendPort),
            "--no-open",
        ]
        var env = ProcessInfo.processInfo.environment
        env["PATH"] = "/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin:" + (env["PATH"] ?? "")
        proc.environment = env
        proc.currentDirectoryURL = dataDir
        if let fh = logHandle {
            proc.standardOutput = fh
            proc.standardError = fh
        }
        proc.terminationHandler = { [weak self] p in
            let code = p.terminationStatus
            DispatchQueue.main.async {
                guard let self = self, !self.isShuttingDown else { return }
                self.showFatalAlert(
                    title: "Backend Exited Unexpectedly",
                    message: "strata_ui.py exited with status \(code).\nCheck /tmp/strata-metal-app.log for details."
                )
            }
        }

        do {
            try proc.run()
            backendProcess = proc
        } catch {
            showFatalAlert(title: "Launch Failed", message: "Could not start backend: \(error.localizedDescription)")
            return
        }

        waitForBackendAndLoad(attempt: 0)
    }

    private func waitForBackendAndLoad(attempt: Int) {
        guard !isShuttingDown else { return }
        let stateURL = URL(string: "http://127.0.0.1:\(backendPort)/api/state")!
        var req = URLRequest(url: stateURL)
        req.timeoutInterval = 1.0
        URLSession.shared.dataTask(with: req) { [weak self] _, response, _ in
            guard let self = self, !self.isShuttingDown else { return }
            if let http = response as? HTTPURLResponse, http.statusCode == 200 {
                DispatchQueue.main.async {
                    self.webView.load(URLRequest(url: self.backendURL))
                }
                return
            }
            if attempt >= 60 {
                DispatchQueue.main.async {
                    self.showFatalAlert(
                        title: "Backend Timeout",
                        message: "Strata-Metal UI did not respond on port \(self.backendPort).\nCheck /tmp/strata-metal-app.log for details."
                    )
                }
                return
            }
            DispatchQueue.global(qos: .utility).asyncAfter(deadline: .now() + 0.15) {
                self.waitForBackendAndLoad(attempt: attempt + 1)
            }
        }.resume()
    }

    private func stopBackend() {
        isShuttingDown = true
        guard let proc = backendProcess else { return }
        backendProcess = nil
        if proc.isRunning {
            proc.terminate()
            let deadline = Date().addingTimeInterval(4.0)
            while proc.isRunning && Date() < deadline {
                Thread.sleep(forTimeInterval: 0.1)
            }
            if proc.isRunning {
                kill(proc.processIdentifier, SIGKILL)
            }
        }
        try? logHandle?.close()
        logHandle = nil
    }

    func webView(
        _ webView: WKWebView,
        decidePolicyFor navigationAction: WKNavigationAction,
        decisionHandler: @escaping (WKNavigationActionPolicy) -> Void
    ) {
        if let url = navigationAction.request.url,
           let scheme = url.scheme?.lowercased(),
           (scheme == "http" || scheme == "https"),
           url.host != "127.0.0.1" && url.host != "localhost" {
            NSWorkspace.shared.open(url)
            decisionHandler(.cancel)
            return
        }
        decisionHandler(.allow)
    }

    @objc private func reloadUI() {
        webView.load(URLRequest(url: backendURL))
    }

    @objc private func openInBrowser() {
        NSWorkspace.shared.open(backendURL)
    }

    @objc private func openDataFolder() {
        try? FileManager.default.createDirectory(at: dataDir, withIntermediateDirectories: true)
        NSWorkspace.shared.open(dataDir)
    }
}

let app = NSApplication.shared
app.setActivationPolicy(.regular)
let delegate = AppDelegate()
app.delegate = delegate
app.run()
