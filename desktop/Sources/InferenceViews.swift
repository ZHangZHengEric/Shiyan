import SwiftUI

struct CompletionView: View {
    @ObservedObject var lab: Lab
    @ObservedObject var draft: GenerationDraft

    var body: some View {
        HStack(alignment: .top, spacing: LabLayout.panelGap) {
            VStack(spacing: LabLayout.panelGap) {
                Card(title: "原文", icon: "square.and.pencil") {
                    LabEditor(text: $draft.input, height: 96).accessibilityLabel("待补全的原文")
                    HStack {
                        Spacer()
                        RunButton(lab: lab, page: .completion, input: draft.input, title: "补全文本", icon: "text.append")
                    }
                }
                Card(title: "续写预览", icon: "doc.richtext") {
                    HStack(spacing: 14) {
                        Label("原文", systemImage: "circle.fill").foregroundStyle(Color.ink)
                        Label("模型补全", systemImage: "circle.fill").foregroundStyle(Color.pine)
                    }.font(.caption)
                    Text(preview)
                        .font(.system(size: 16, design: .serif)).lineSpacing(6)
                        .frame(maxWidth: .infinity, minHeight: 60, alignment: .topLeading).textSelection(.enabled)
                    if !draft.metrics.isEmpty { Text(draft.metrics).font(.caption.monospacedDigit()).foregroundStyle(Color.quiet) }
                }
            }
            InferenceParameters(settings: $draft.settings, context: lab.info.context).frame(width: LabLayout.inspectorWidth)
        }
    }

    private var preview: AttributedString {
        var prefix = AttributedString(draft.submitted ?? draft.input)
        prefix.foregroundColor = .ink
        var suffix = AttributedString(draft.output)
        suffix.foregroundColor = .pine
        suffix.inlinePresentationIntent = .stronglyEmphasized
        return prefix + suffix
    }
}

struct ChatView: View {
    @ObservedObject var lab: Lab
    @ObservedObject var draft: GenerationDraft
    @State private var showParameters = false

    var body: some View {
        VStack(spacing: LabLayout.panelGap) {
            HStack(spacing: 12) {
                Mark().frame(width: 36, height: 36)
                VStack(alignment: .leading, spacing: 3) {
                    Text("Shiyan 1").font(.system(size: 18, weight: .medium, design: .serif))
                    Text(lab.name).lineLimit(1).truncationMode(.middle).font(.caption.monospaced()).foregroundStyle(Color.quiet)
                }
                Spacer()
                Button { lab.newChat() } label: { Label("新对话", systemImage: "square.and.pencil") }
                    .buttonStyle(ActionStyle()).disabled(lab.busy || (lab.turns.isEmpty && draft.input.isEmpty))
                Button(lab.hasModel ? "切换模型" : "载入模型") { lab.chooseModel() }
                    .buttonStyle(ActionStyle()).disabled(lab.busy)
                Button { showParameters.toggle() } label: { Label("推理参数", systemImage: "slider.horizontal.3") }
                    .buttonStyle(ActionStyle()).popover(isPresented: $showParameters, arrowEdge: .bottom) {
                        InferenceParameters(settings: $draft.settings, context: lab.info.context, showsChatFormat: true, supportsThinking: lab.info.supportsThinking)
                            .frame(width: LabLayout.inspectorWidth + 24)
                    }
            }

            ScrollViewReader { proxy in
                ScrollView {
                    VStack(alignment: .leading, spacing: 22) {
                        ForEach(lab.turns) { turn in
                            exchange(user: turn.prompt, assistant: turn.result, metrics: turn.metrics, reasoning: turn.reasoning)
                        }
                        if let pending = draft.submitted {
                            exchange(user: pending, assistant: draft.output, metrics: "", pending: true)
                        }
                        Color.clear.frame(height: 1).id("bottom")
                    }.padding(LabLayout.panelInset)
                }
                .overlay {
                    if lab.turns.isEmpty && draft.submitted == nil {
                        VStack(spacing: 12) {
                            Image(systemName: "bubble.left.and.bubble.right").font(.system(size: 32, weight: .light))
                            Text("和 Shiyan 1 聊聊").font(.headline)
                        }.foregroundStyle(Color.pine).allowsHitTesting(false)
                    }
                }
                .onAppear { proxy.scrollTo("bottom", anchor: .bottom) }
                .onChange(of: draft.output) { _, _ in proxy.scrollTo("bottom", anchor: .bottom) }
                .onChange(of: draft.submitted) { _, _ in proxy.scrollTo("bottom", anchor: .bottom) }
                .onChange(of: lab.turns.last?.id) { _, _ in proxy.scrollTo("bottom", anchor: .bottom) }
            }
            .frame(maxWidth: .infinity, maxHeight: .infinity)
            .labPanel()

            HStack(alignment: .center, spacing: 12) {
                ZStack(alignment: .topLeading) {
                    ChatInput(text: $draft.input, editable: lab.active != .chat) {
                        lab.start(.chat)
                    }.frame(height: 46)
                    if draft.input.isEmpty {
                        Text("给 Shiyan 1 发消息…").font(.system(size: 14)).foregroundStyle(Color.quiet)
                            .padding(.leading, 5).padding(.top, 1).allowsHitTesting(false)
                    }
                }
                RunButton(lab: lab, page: .chat, input: draft.input, title: "发送", icon: "arrow.up")
                    .keyboardShortcut(.return, modifiers: .command)
            }.padding(.leading, 15).padding(.trailing, LabLayout.panelInset)
                .padding(.vertical, 10).labPanel()
        }
    }

    private func exchange(user: String, assistant: String, metrics: String, reasoning: String? = nil, pending: Bool = false) -> some View {
        VStack(alignment: .leading, spacing: 14) {
            HStack {
                Spacer(minLength: 48)
                Text(user).padding(12).background(Color.mist, in: RoundedRectangle(cornerRadius: 14)).textSelection(.enabled)
            }
            HStack(alignment: .top, spacing: 10) {
                Mark().frame(width: 28, height: 28)
                VStack(alignment: .leading, spacing: 6) {
                    Text("Shiyan 1").font(.caption.weight(.semibold)).foregroundStyle(Color.pine)
                    if let reasoning, !reasoning.isEmpty {
                        DisclosureGroup("思考过程") { Text(reasoning).font(.callout).textSelection(.enabled) }
                    }
                    Text(assistant.isEmpty ? (pending ? "正在回复…" : "（模型输出了结束标记）") : assistant)
                        .lineSpacing(5).textSelection(.enabled)
                    if !metrics.isEmpty { Text(metrics).font(.caption.monospacedDigit()).foregroundStyle(Color.quiet) }
                }
                Spacer(minLength: 30)
            }
        }
    }
}

private final class ChatTextView: NSTextView {
    var send: (() -> Void)?

    override func keyDown(with event: NSEvent) {
        let modifiers = event.modifierFlags.intersection([.shift, .command, .option, .control])
        if isEditable, [36, 76].contains(event.keyCode), !hasMarkedText() {
            if modifiers.isEmpty {
                if !event.isARepeat { send?() }
                return
            }
            if modifiers == .shift {
                insertNewlineIgnoringFieldEditor(self)
                return
            }
        }
        super.keyDown(with: event)
    }
}

private struct ChatInput: NSViewRepresentable {
    @Binding var text: String
    let editable: Bool
    let send: () -> Void

    final class Coordinator: NSObject, NSTextViewDelegate {
        var text: Binding<String>
        init(_ text: Binding<String>) { self.text = text }
        func textDidChange(_ notification: Notification) {
            if let view = notification.object as? NSTextView { text.wrappedValue = view.string }
        }
    }

    func makeCoordinator() -> Coordinator { Coordinator($text) }

    func makeNSView(context: Context) -> NSScrollView {
        let scroll = NSScrollView()
        let view = ChatTextView()
        view.isRichText = false
        view.drawsBackground = false
        view.font = .systemFont(ofSize: 14)
        view.allowsUndo = true
        view.isVerticallyResizable = true
        view.autoresizingMask = [.width]
        view.textContainer?.widthTracksTextView = true
        view.setAccessibilityLabel("聊天消息")
        view.delegate = context.coordinator
        scroll.hasVerticalScroller = true
        scroll.autohidesScrollers = true
        scroll.drawsBackground = false
        scroll.documentView = view
        return scroll
    }

    func updateNSView(_ scroll: NSScrollView, context: Context) {
        guard let view = scroll.documentView as? ChatTextView else { return }
        context.coordinator.text = $text
        if view.string != text && !view.hasMarkedText() { view.string = text }
        view.isEditable = editable
        view.send = send
    }
}

struct LabEditor: View {
    @Binding var text: String
    let height: CGFloat
    var body: some View {
        TextEditor(text: $text).font(.system(size: 14)).scrollContentBackground(.hidden)
            .padding(7).frame(height: height).background(Color.paper.opacity(0.7), in: RoundedRectangle(cornerRadius: 7))
            .overlay(RoundedRectangle(cornerRadius: 7).strokeBorder(Color.ink.opacity(0.14)))
    }
}

struct RunButton: View {
    @ObservedObject var lab: Lab
    let page: Page
    let input: String
    let title: String
    let icon: String

    var body: some View {
        if lab.active == page {
            Button { lab.stop() } label: { Label("停止", systemImage: "stop.fill") }.buttonStyle(ActionStyle())
        } else {
            Button { lab.start(page) } label: { Label(title, systemImage: icon) }.buttonStyle(ActionStyle(primary: true))
                .disabled(lab.busy || !lab.hasModel || input.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty)
        }
    }
}

struct DevicePicker: View {
    @Binding var device: String
    var body: some View {
        HStack(spacing: 8) {
            Text("计算设备")
            Spacer(minLength: 8)
            Picker("计算设备", selection: $device) {
                Text("自动").tag("auto"); Text("CPU").tag("cpu"); Text("Metal / MPS").tag("mps")
            }.labelsHidden().frame(width: 110)
        }
    }
}

struct InferenceParameters: View {
    @Binding var settings: Settings
    let context: Int?
    var showsChatFormat = false
    var supportsThinking = false
    var body: some View {
        Card(title: "推理参数", icon: "slider.horizontal.3") {
            if showsChatFormat {
                let available = supportsThinking && settings.mode != "qa"
                Toggle("思考", isOn: Binding(
                    get: { available && settings.reasoningEffort != nil },
                    set: { settings.reasoningEffort = $0 ? "medium" : nil }
                )).toggleStyle(.switch).disabled(!available)
                if available, settings.reasoningEffort != nil {
                    Picker("思考强度", selection: Binding(
                        get: { settings.reasoningEffort ?? "medium" },
                        set: { settings.reasoningEffort = $0 }
                    )) {
                        Text("低").tag("low")
                        Text("中").tag("medium")
                        Text("高").tag("high")
                    }.pickerStyle(.segmented)
                }
            }
            OutputLimitField(value: $settings.tokens,
                range: (showsChatFormat && supportsThinking && settings.mode != "qa" && settings.reasoningEffort != nil ? 3 : 1)...max(3, (context ?? 2048) - 1))
            Divider()
            HStack {
                Text("解码")
                Spacer()
                Picker("解码", selection: $settings.sample) { Text("贪心").tag(false); Text("采样").tag(true) }
                    .labelsHidden().pickerStyle(.segmented).frame(width: 110)
            }
            Group {
                slider("温度", $settings.temperature, 0.05...2, 0.05)
                slider("Top-P", $settings.topP, 0.05...1, 0.05)
                integerRow("Top-K", $settings.topK, 0...200)
            }.disabled(!settings.sample).opacity(settings.sample ? 1 : 0.52)
            slider("重复惩罚", $settings.penalty, 1...2, 0.01)
            HStack {
                Text("随机种子")
                Spacer()
                TextField("种子", value: $settings.seed, format: .number.grouping(.never))
                    .multilineTextAlignment(.trailing).monospacedDigit().frame(width: 72)
            }
            DevicePicker(device: $settings.device)
            if showsChatFormat {
                HStack {
                    Text("对话格式")
                    Spacer()
                    Picker("对话格式", selection: $settings.mode) {
                        Text("跟随模型").tag("auto")
                        Text("纯文本对话").tag("qa")
                        Text("模型对话模板").tag("agent")
                    }.labelsHidden().frame(width: 110)
                }
            }
        }.font(.callout)
    }

    private func integerRow(_ title: String, _ value: Binding<Int>, _ range: ClosedRange<Int>) -> some View {
        HStack(spacing: 8) {
            Text(title)
            Spacer()
            Text(String(value.wrappedValue)).monospacedDigit()
            Stepper(title, value: value, in: range).labelsHidden().fixedSize()
        }
    }

    private func slider(_ title: String, _ value: Binding<Double>, _ range: ClosedRange<Double>, _ step: Double) -> some View {
        VStack(spacing: 2) {
            HStack { Text(title); Spacer(); Text(String(format: "%.2f", value.wrappedValue)).monospacedDigit().foregroundStyle(Color.quiet) }
            Slider(value: value, in: range, step: step).labelsHidden().accessibilityLabel(title).controlSize(.small)
        }
    }
}

private struct OutputLimitField: View {
    @Binding var value: Int
    let range: ClosedRange<Int>
    @State private var editing: String?
    @FocusState private var focused: Bool

    private var rangeHint: String { "请输入 \(range.lowerBound)–\(range.upperBound) 的整数" }

    var body: some View {
        VStack(alignment: .trailing, spacing: 4) {
            HStack(spacing: 8) {
                Text("输出上限")
                Spacer()
                TextField("输出上限", text: Binding(
                    get: { editing ?? String(value) },
                    set: { input in
                        editing = input
                        if let number = Int(input), range.contains(number) { value = number }
                    }
                ))
                .focused($focused).onSubmit { focused = false }
                .accessibilityLabel("输出上限").help(rangeHint)
                .multilineTextAlignment(.trailing).monospacedDigit().frame(width: 70)
                Stepper("调整输出上限", value: Binding(
                    get: { value }, set: { value = $0; editing = nil }
                ), in: range).labelsHidden().fixedSize()
            }
            if let editing, Int(editing).map(range.contains) != true {
                Text(rangeHint).font(.caption).foregroundStyle(.secondary)
            }
        }
        .onChange(of: focused) { _, active in if !active { editing = nil } }
        .onChange(of: range, initial: true) { _, allowed in
            value = min(max(value, allowed.lowerBound), allowed.upperBound)
        }
    }
}
