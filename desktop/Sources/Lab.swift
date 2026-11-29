import AppKit
import SwiftUI

enum Page: String, CaseIterable {
    case completion = "文本补全", chat = "多轮聊天", evaluation = "困惑度评估", history = "实验记录"
    var icon: String {
        switch self {
        case .completion: return "text.append"
        case .chat: return "bubble.left.and.bubble.right"
        case .evaluation: return "chart.bar.xaxis"
        case .history: return "clock.arrow.circlepath"
        }
    }
}

struct Settings: Codable {
    var mode = "qa"
    var reasoningEffort: String?
    var sample = false
    var tokens = 64
    var temperature = 0.75
    var topP = 0.9
    var topK = 40
    var penalty = 1.08
    var seed = 44
    var device = "auto"
}

final class GenerationDraft: ObservableObject {
    @Published var input: String
    @Published var settings: Settings
    @Published var submitted: String?
    @Published var output = ""
    @Published var metrics = ""

    init(input: String, mode: String) {
        self.input = input
        settings = Settings(mode: mode)
    }

    func resetResult(for input: String? = nil) {
        submitted = input
        output = ""
        metrics = ""
    }
}

struct Record: Codable, Identifiable {
    var id = UUID()
    var date = Date()
    let action: String
    let model: String
    let prompt: String
    let result: String
    let settings: Settings
    // Older records may describe a local training run. Preserve their metadata.
    var steps: Int?
    var rate: Double?
    let metrics: String
    var output: String?
    var previousTurn: UUID?
    var reasoning: String?

    var page: Page? {
        switch action {
        case "generate": return settings.mode == "raw" ? .completion : .chat
        case "evaluate": return .evaluation
        default: return nil
        }
    }
}

struct ModelInfo {
    var context: Int?
    var layers: Int?
    var supportsThinking = false
    init(path: String) {
        let url = URL(fileURLWithPath: path).appendingPathComponent("config.json")
        guard let data = try? Data(contentsOf: url),
              let cfg = try? JSONSerialization.jsonObject(with: data) as? [String: Any] else { return }
        let folder = url.deletingLastPathComponent()
        var template = try? String(contentsOf: folder.appendingPathComponent("chat_template.jinja"), encoding: .utf8)
        if template == nil, let data = try? Data(contentsOf: folder.appendingPathComponent("tokenizer_config.json")),
           let tokenizer = try? JSONSerialization.jsonObject(with: data) as? [String: Any] {
            template = tokenizer["chat_template"] as? String
        }
        supportsThinking = template?.contains("reasoning_effort") == true && template?.contains("<|think_end|>") == true
        context = cfg["max_position_embeddings"] as? Int
        layers = cfg["num_hidden_layers"] as? Int
    }
}

struct Event: Decodable {
    var kind: String
    var device: String?
    var text: String?
    var loss: Double?
    var perplexity: Double?
    var tokens: Int?
    var inputTokens: Int?
    var seconds: Double?
    var historyTurns: Int?
    var thinkingTokens: Int?
    var reasoning: String?

}

final class Lab: ObservableObject {
    @Published var page = Page.completion
    let completion = GenerationDraft(input: "清晨，街角的书店刚刚开门，", mode: "raw")
    let chatDraft = GenerationDraft(input: "", mode: "auto")
    @Published var turns: [Record] = []
    @Published var evaluationDevice = "auto"
    @Published var corpus = "北京是中国的首都。上海位于长江入海口。杭州是浙江省的省会。"
    @Published var model: String
    @Published var info: ModelInfo
    @Published var busy = false
    @Published var active: Page?
    @Published var status = "就绪"
    @Published var assessment: Event?
    @Published var records: [Record] = []
    @Published var error: String?
    var child: Process?
    private var cancelled = false
    private var runID = UUID()
    let support: URL
    let resources: URL
    var hasModel: Bool { info.context != nil }
    var name: String { hasModel ? URL(fileURLWithPath: model).lastPathComponent : "选择模型目录" }

    init() {
        resources = Bundle.main.resourceURL ?? URL(fileURLWithPath: ".")
        support = FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask)[0]
            .appendingPathComponent("ShiyanLab")
        let bundled = (try? String(contentsOf: resources.appendingPathComponent("initial-model.txt"), encoding: .utf8)) ?? ""
        let saved = UserDefaults.standard.string(forKey: "modelPath") ?? ""
        let path = FileManager.default.fileExists(atPath: saved + "/config.json") ? saved : bundled
        model = path
        info = ModelInfo(path: path)
        if let data = try? Data(contentsOf: support.appendingPathComponent("history.json")) {
            do { records = try JSONDecoder().decode([Record].self, from: data) }
            catch { self.error = "无法读取实验记录：\(error.localizedDescription)" }
        }
    }

    func selectModel(_ path: String) {
        guard !busy else { return }
        let url = URL(fileURLWithPath: path)
        guard let data = try? Data(contentsOf: url.appendingPathComponent("config.json")),
              let cfg = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
              cfg["model_type"] as? String == "qwen3",
              FileManager.default.fileExists(atPath: path + "/tokenizer.json"),
              ["model.safetensors", "model.safetensors.index.json"].contains(where: {
                  FileManager.default.fileExists(atPath: path + "/" + $0)
              }) else {
            error = "请选择包含 Shiyan 1 配置、tokenizer.json 和 safetensors 权重的 checkpoint 文件夹。"
            return
        }
        guard model != path else { return }
        model = path
        info = ModelInfo(path: path)
        UserDefaults.standard.set(path, forKey: "modelPath")
        completion.resetResult()
        newChat()
        assessment = nil
        status = "就绪"
    }

    func chooseModel() {
        let dialog = NSOpenPanel()
        dialog.canChooseFiles = false
        dialog.canChooseDirectories = true
        dialog.prompt = "载入模型"
        if dialog.runModal() == .OK, let url = dialog.url { selectModel(url.path) }
    }

    func chooseCorpus() {
        let dialog = NSOpenPanel()
        dialog.allowedContentTypes = [.plainText]
        if dialog.runModal() == .OK, let url = dialog.url {
            do {
                let size = try url.resourceValues(forKeys: [.fileSizeKey]).fileSize ?? 0
                guard size <= 1_000_000 else { error = "本地短实验支持 1 MB 以内的 UTF-8 文本。"; return }
                corpus = try String(contentsOf: url, encoding: .utf8)
            } catch { self.error = error.localizedDescription }
        }
    }

    func stop() {
        guard let child, child.isRunning else { return }
        cancelled = true
        status = "正在停止"
        child.terminate()
    }

    func newChat() {
        guard active != .chat else { return }
        turns.removeAll()
        chatDraft.resetResult()
        chatDraft.input = ""
    }

    func restore(_ record: Record) {
        guard !busy, let target = record.page else { return }
        selectModel(record.model)
        guard error == nil else { return }
        if target == .evaluation {
            corpus = record.prompt
            evaluationDevice = record.settings.device
            assessment = nil
        } else if target == .chat {
            newChat()
            chatDraft.settings = record.settings
            let byID = Dictionary(records.map { ($0.id, $0) }, uniquingKeysWith: { first, _ in first })
            var chain: [Record] = []
            var visited = Set<UUID>()
            var next: Record? = record
            while let turn = next, visited.insert(turn.id).inserted {
                chain.append(turn)
                next = turn.previousTurn.flatMap { byID[$0] }
            }
            turns = chain.reversed()
        } else {
            let draft = completion
            draft.input = record.prompt
            draft.settings = record.settings
            draft.resetResult(for: record.prompt)
            draft.output = record.result
            draft.metrics = record.metrics
        }
        page = target
    }

    func start(_ target: Page) {
        guard !busy, hasModel else { return }
        let draft: GenerationDraft?
        switch target {
        case .completion: draft = completion
        case .chat: draft = chatDraft
        case .evaluation: draft = nil
        case .history: return
        }
        let action = draft == nil ? "evaluate" : "generate"
        let input = draft?.input ?? corpus
        guard !input.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else { return }
        guard input.utf8.count <= 1_000_000 else { error = "单次实验支持 1 MB 以内的文本。"; return }
        var settings = draft?.settings ?? Settings(device: evaluationDevice)
        if target != .chat || !info.supportsThinking || settings.mode == "qa" { settings.reasoningEffort = nil }
        let s = settings, modelPath = model
        var req: [String: Any] = [
            "action": action, "model": model, "text": input, "device": s.device, "mode": s.mode,
            "seed": s.seed, "tokens": s.tokens, "temperature": s.temperature, "topP": s.topP,
            "topK": s.topK, "penalty": s.penalty, "sample": s.sample
        ]
        let previousTurn = target == .chat ? turns.last?.id : nil
        let historyCount = turns.count
        if target == .chat {
            // Each turn consumes multiple tokens. Bound the IPC payload for long sessions.
            let window = max(0, (info.context ?? 2048) - s.tokens)
            req["reasoning_effort"] = s.reasoningEffort ?? "off"
            req["history"] = turns.suffix(window).map {
                ["user": $0.prompt, "assistant": $0.result, "reasoning_content": $0.reasoning ?? "",
                 "reasoning_effort": $0.settings.reasoningEffort ?? "off"]
            }
        }
        let process = Process(), pipe = Pipe()
        do {
            let python = try String(contentsOf: resources.appendingPathComponent("python.txt"), encoding: .utf8)
            process.executableURL = URL(fileURLWithPath: python)
            process.arguments = ["-u", resources.appendingPathComponent("worker.py").path]
            process.environment = ProcessInfo.processInfo.environment.merging(
                ["PYTHONNOUSERSITE":"1", "PYTHONDONTWRITEBYTECODE":"1", "HF_HUB_OFFLINE":"1",
                 "PYTORCH_ENABLE_MPS_FALLBACK":"1"]) { _, new in new }
            // File-backed stdin also handles large imported corpora without blocking the UI.
            let inputURL = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
            try JSONSerialization.data(withJSONObject: req).write(to: inputURL, options: .atomic)
            defer { try? FileManager.default.removeItem(at: inputURL) }
            let handle = try FileHandle(forReadingFrom: inputURL)
            defer { try? handle.close() }
            process.standardInput = handle
            process.standardOutput = pipe
            process.standardError = pipe
            try process.run()
        } catch { self.error = "无法启动本地运行环境：\(error.localizedDescription)"; return }
        cancelled = false; busy = true; active = target; status = "正在加载模型"; child = process
        if target == .chat { chatDraft.input = "" }
        if let draft { draft.resetResult(for: input) }
        else { assessment = nil }
        let id = UUID()
        runID = id
        DispatchQueue.global(qos: .userInitiated).async {
            var buffer = Data(), diagnostic = ""
            let handle = pipe.fileHandleForReading
            while true {
                let chunk = handle.availableData
                if chunk.isEmpty { break }
                buffer.append(chunk)
                while let end = buffer.firstIndex(of: 10) {
                    let line = Data(buffer[..<end])
                    buffer.removeSubrange(...end)
                    guard let event = try? JSONDecoder().decode(Event.self, from: line) else {
                        diagnostic = String(decoding: line, as: UTF8.self)
                        continue
                    }
                    DispatchQueue.main.async {
                        guard self.runID == id, !self.cancelled else { return }
                        switch event.kind {
                        case "loaded": self.status = "\(event.device ?? "") · 运行中"
                        case "thinking": self.status = "正在思考"
                        case "answer_start": self.status = "正在回复"
                        case "delta": draft?.output += event.text ?? ""
                        case "error": self.error = event.text; self.status = "运行失败"
                        case "done":
                            var metrics: String
                            let result: String
                            if let draft {
                                result = event.text ?? ""
                                metrics = String(format: "输入 %d · 输出 %d token · %.2f 秒", event.inputTokens ?? 0, event.tokens ?? 0, event.seconds ?? 0)
                                if s.reasoningEffort != nil { metrics += " · 思考 \(event.thinkingTokens ?? 0) token" }
                                if target == .chat, let used = event.historyTurns, historyCount > 0 {
                                    metrics += " · 引用历史 \(used)/\(historyCount) 轮"
                                }
                                draft.output = result
                                draft.metrics = metrics
                            } else {
                                guard let loss = event.loss, let ppl = event.perplexity, let count = event.tokens else {
                                    self.status = "运行失败"; self.error = "评估结果缺少指标。"; return
                                }
                                metrics = String(format: "Loss（平均交叉熵） %.4f · %d 个 token", loss, count)
                                result = String(format: "困惑度 %.2f", ppl)
                                self.assessment = event
                            }
                            self.status = "已完成"
                            let record = Record(action: action, model: modelPath, prompt: input,
                                result: result, settings: s, metrics: metrics, previousTurn: previousTurn, reasoning: event.reasoning)
                            if target == .chat {
                                self.turns.append(record)
                                self.chatDraft.resetResult()
                            }
                            self.records.insert(record, at: 0)
                            self.persist()
                        default: break
                        }
                    }
                }
            }
            process.waitUntilExit()
            let failure = diagnostic
            DispatchQueue.main.async {
                guard self.runID == id else { return }
                if self.cancelled { self.status = "已停止" }
                else if process.terminationStatus != 0 && self.status != "运行失败" {
                    self.status = "运行失败"; self.error = failure.isEmpty ? "本地进程意外退出。" : failure
                }
                if target == .chat, self.chatDraft.submitted != nil {
                    self.chatDraft.input = input
                    self.chatDraft.resetResult()
                }
                self.child = nil; self.busy = false; self.active = nil
            }
        }
    }

    private func persist() {
        do {
            try FileManager.default.createDirectory(at: support, withIntermediateDirectories: true)
            try JSONEncoder().encode(records).write(to: support.appendingPathComponent("history.json"), options: .atomic)
        } catch { self.error = "记录保存失败：\(error.localizedDescription)" }
    }
}
