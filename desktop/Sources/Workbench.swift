import SwiftUI

struct Workbench: View {
    @ObservedObject var lab: Lab
    @State private var expanded: UUID?
    var body: some View {
        HStack(spacing: 0) {
            sidebar.frame(width: 172)
            VStack(spacing: 0) {
                HStack {
                    Text(lab.page.rawValue).font(.system(size: 24, weight: .semibold))
                    Spacer()
                    if lab.busy { ProgressView().controlSize(.small) }
                    Circle().fill(lab.busy ? Color.orange : Color.pine).frame(width: 7, height: 7)
                    Text(lab.status).font(.callout).foregroundStyle(Color.quiet)
                }.labPageWidth().padding(.vertical, 16)
                Divider()
                if lab.page == .chat {
                    ChatView(lab: lab, draft: lab.chatDraft)
                        .padding(.vertical, LabLayout.pageInset).labPageWidth()
                } else {
                    ScrollView {
                        VStack(alignment: .leading, spacing: LabLayout.panelGap) {
                            if lab.page == .completion || lab.page == .evaluation { hero }
                            switch lab.page {
                            case .completion: CompletionView(lab: lab, draft: lab.completion)
                            case .evaluation: evaluation
                            case .history: history
                            case .chat: EmptyView()
                            }
                        }.padding(.vertical, LabLayout.pageInset).labPageWidth()
                    }
                }
            }.background(Color.paper)
        }.foregroundStyle(Color.ink).tint(.pine).preferredColorScheme(.light)
        .frame(minWidth: 920, minHeight: 600)
        .alert("实验提示", isPresented: Binding(get: { lab.error != nil }, set: { if !$0 { lab.error = nil } })) {
            Button("知道了") { lab.error = nil }
        } message: { Text(lab.error ?? "") }
    }

    var sidebar: some View {
        VStack(alignment: .leading, spacing: 6) {
            HStack(spacing: 8) {
                Mark().frame(width: 36, height: 36)
                VStack(alignment: .leading, spacing: 1) {
                    Text("拾言").font(.system(size: 21, weight: .semibold))
                    Text("模型实验室").font(.caption).foregroundStyle(.white.opacity(0.65))
                }
            }.padding(.bottom, 34)
            ForEach(Page.allCases, id: \.self) { p in
                Button { lab.page = p } label: {
                    HStack(spacing: 8) {
                        Image(systemName: p.icon).frame(width: 36)
                        Text(p.rawValue).fontWeight(.medium)
                        Spacer()
                    }.frame(height: 38).contentShape(Rectangle())
                    .background(lab.page == p ? Color.pear.opacity(0.15) : Color.clear, in: RoundedRectangle(cornerRadius: 8))
                    .foregroundStyle(lab.page == p ? Color.pear : .white.opacity(0.74))
                }.buttonStyle(.plain)
            }
            Spacer()
            Divider().overlay(.white.opacity(0.2))
            HStack(spacing: 8) {
                Image(systemName: "desktopcomputer").frame(width: 36)
                Text("本地工作区")
            }.font(.caption).foregroundStyle(.white.opacity(0.70)).padding(.top, 10)
        }.padding(.horizontal, 14).padding(.vertical, 24)
        .frame(maxHeight: .infinity).foregroundStyle(.white).background(Color.ink)
    }

    var hero: some View {
        ZStack(alignment: .leading) {
            LinearGradient(colors: [Color.ink, Color(red: 0.13, green: 0.29, blue: 0.24), Color.pine], startPoint: .leading, endPoint: .trailing)
            GeometryReader { geo in
                Terrain().frame(width: geo.size.width * 0.54).frame(maxWidth: .infinity, alignment: .trailing)
                    .mask(LinearGradient(stops: [.init(color: .clear, location: 0.43), .init(color: .white, location: 0.64)], startPoint: .leading, endPoint: .trailing))
            }
            VStack(alignment: .leading, spacing: 8) {
                Text(lab.hasModel ? lab.name : "尚未加载模型").font(.system(size: 11, weight: .medium, design: .monospaced))
                    .foregroundStyle(Color.pear)
                Text("Shiyan 1").font(.system(size: 39, weight: .medium, design: .serif))
                HStack(spacing: 12) {
                    if let layers = lab.info.layers, let context = lab.info.context {
                        Text("\(layers) 层   ·   \(context.formatted()) 上下文")
                    }
                    Button(lab.hasModel ? "切换模型 ↗" : "载入模型 ↗") { lab.chooseModel() }
                        .buttonStyle(.plain).underline().disabled(lab.busy)
                }.font(.caption).foregroundStyle(.white.opacity(0.87))
            }.padding(.horizontal, LabLayout.panelInset)
        }.frame(height: 137).foregroundStyle(.white).clipShape(RoundedRectangle(cornerRadius: 16))
    }

    var evaluation: some View {
        HStack(alignment: .top, spacing: LabLayout.panelGap) {
            Card(title: "评估文本", icon: "doc.text") {
                LabEditor(text: $lab.corpus, height: 145).accessibilityLabel("困惑度评估文本")
                DevicePicker(device: $lab.evaluationDevice)
                Divider()
                HStack {
                    Button("导入 TXT") { lab.chooseCorpus() }.buttonStyle(ActionStyle())
                    Spacer()
                    RunButton(lab: lab, page: .evaluation, input: lab.corpus, title: "计算困惑度", icon: "play.fill")
                }
            }
            Card(title: "评估结果", icon: "chart.bar.xaxis") {
                if let score = lab.assessment, let ppl = score.perplexity, let loss = score.loss {
                    Text(String(format: "%.2f", ppl)).font(.system(size: 32, weight: .medium, design: .rounded))
                    Text("困惑度（PPL）").font(.caption).foregroundStyle(Color.quiet)
                    Divider()
                    LabeledContent("Loss（平均交叉熵）", value: String(format: "%.4f", loss)).monospacedDigit()
                    LabeledContent("计分 token", value: "\(score.tokens ?? 0)").monospacedDigit()
                } else {
                    Text(lab.active == .evaluation ? "正在计算困惑度…" : "在同一份文本上比较 checkpoint，困惑度越低，模型对这份文本的预测越准确。")
                        .font(.callout).foregroundStyle(Color.quiet).fixedSize(horizontal: false, vertical: true)
                }
            }.frame(width: LabLayout.inspectorWidth)
        }
    }

    var history: some View {
        VStack(spacing: 12) {
            if lab.records.isEmpty {
                Card(title: "还没有实验记录", icon: "clock") {
                    Text("在这里查看每次推理与评估的输入、参数和结果。").foregroundStyle(Color.quiet)
                }
            }
            ForEach(lab.records) { r in
                VStack(alignment: .leading, spacing: 12) {
                    Button {
                        expanded = expanded == r.id ? nil : r.id
                    } label: {
                        HStack {
                            VStack(alignment: .leading, spacing: 5) {
                                Text(r.page?.rawValue ?? "历史训练记录").bold()
                                Text(r.prompt).lineLimit(1).foregroundStyle(Color.quiet)
                            }
                            Spacer()
                            Text(r.date.formatted(date: .abbreviated, time: .shortened))
                                .font(.caption.monospacedDigit()).foregroundStyle(Color.quiet).fixedSize()
                            Image(systemName: expanded == r.id ? "chevron.up" : "chevron.down")
                        }.contentShape(Rectangle())
                    }.buttonStyle(.plain)
                    if expanded == r.id {
                        Divider()
                        Text(r.model).font(.caption.monospaced()).textSelection(.enabled)
                        Text(r.prompt).textSelection(.enabled)
                        Text(r.result).textSelection(.enabled)
                        Text(r.metrics).font(.caption)
                        Text(details(r)).font(.caption).foregroundStyle(Color.quiet)
                        if let path = r.output { Text(path).font(.caption).textSelection(.enabled) }
                        Button(r.page == .chat ? "继续此对话" : "载入实验设置") {
                            lab.restore(r)
                        }.buttonStyle(ActionStyle()).disabled(lab.busy || r.action == "train")
                    }
                }.padding(LabLayout.panelInset).frame(maxWidth: .infinity, alignment: .leading).labPanel()
            }
        }
    }

    func details(_ r: Record) -> String {
        let s = r.settings
        if r.action != "generate" { return "设备 \(s.device)" }
        let decoding = s.sample ? "采样 · 温度 \(s.temperature) · Top-P \(s.topP) · Top-K \(s.topK)" : "贪心"
        return "\(s.mode) · \(decoding) · 上限 \(s.tokens) · 重复惩罚 \(s.penalty) · 种子 \(s.seed) · 设备 \(s.device)"
    }
}
