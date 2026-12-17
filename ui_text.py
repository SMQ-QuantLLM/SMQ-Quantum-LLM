"""Local, per-window display language for the Qt and Tk interfaces."""

LANGUAGES = ("English", "简体中文")

SAMPLING_TIP = (
    "Exact sampling uses circuit gates at temperature 1 and shows amplitudes for the top states. "
    "Wid Step uses Shots and Seed to sample the circuit, then ranks distinct sampled outcomes by probability. "
    "Top states only stores up to 16 of them without saving individual shots. "
    "Wid Step sums all interfering paths by default. Large sums may take exponential time. "
    "Allow estimates first tries the coupled inverse. Top states only can return its amplitudes "
    "without sampling. For compatible circuits, Wid reconstructs the entire ordered shot archive "
    "from the coupled amplitudes and seed. If the inverse is "
    "too large, Wid can use reduced precision, echo resampling or a finite path sample. "
    "The finite path sampler draws from the estimated upper half of outcomes by probability. "
    "Its shot frequencies are conditional. Displayed amplitudes keep their original scale. "
    "Paste a completed 0x register to display its stored results. "
    "Wide sums stream and can take exponential time. "
    "Triple reads amplitudes from the state used for sampling. If a sum is too large, shots are kept. "
    "One-pass projection can approximate interactions when the sum needs multiple passes. "
    "Accuracy may be low. Turn it off to stream the full sum with a provisional |ψ| preview."
    " Sign sampling uses its own one-pass plan and may approximate crossings even when amplitude "
    "projection is off. Wide boundaries use two approximate sweeps per shot."
)

ZH_CN = {
    "Language": "语言",
    "Quantum Studio": "量子工作室",
    "Model": "模型",
    "Checkpoint and device  ·  Ctrl+M": "检查点和设备  ·  Ctrl+M",
    "Studio guide  ·  F1": "使用指南  ·  F1",
    "Run circuit": "运行电路",
    "Run circuit  ·  Ctrl+Enter": "运行电路  ·  Ctrl+Enter",
    "Running…": "运行中…",
    "Training…": "训练中…",
    "Loading…": "加载中…",
    "Circuit editor": "电路编辑器",
    "Find in circuit  ·  Ctrl+F": "在电路中查找  ·  Ctrl+F",
    "Open QASM  ·  Ctrl+O": "打开 QASM  ·  Ctrl+O",
    "Save QASM as…  ·  Ctrl+S": "QASM 另存为…  ·  Ctrl+S",
    "Clear editor  ·  Undo with Ctrl+Z": "清空编辑器  ·  按 Ctrl+Z 撤销",
    "Preset circuit": "预设电路",
    "Bell Pair (OpenQASM 3)": "贝尔对（OpenQASM 3）",
    "Bell Pair (2Q)": "贝尔对（2 量子比特）",
    "GHZ State (4Q)": "GHZ 态（4 量子比特）",
    "GHZ Phase Interferometer (4Q)": "GHZ 相位干涉仪（4 量子比特）",
    "Grover Mark |11> (2Q)": "Grover 标记 |11⟩（2 量子比特）",
    "Cluster State Mixed-Basis (4Q)": "混合基簇态（4 量子比特）",
    "QFT Superposition (3Q)": "QFT 叠加态（3 量子比特）",
    "Validate": "验证",
    "Validate QASM  ·  Ctrl+Shift+Enter": "验证 QASM  ·  Ctrl+Shift+Enter",
    "Find in circuit   ·   Enter for next   ·   Esc to close": "查找   ·   回车查找下一项   ·   Esc 关闭",
    "OpenQASM source": "OpenQASM 源代码",
    "Ln {}, Col {}": "第 {} 行，第 {} 列",
    "No match in this circuit.": "在此电路中未找到匹配项。",
    "Custom circuit": "自定义电路",
    "Run settings": "运行设置",
    "Shots": "测量次数",
    "Number of measurement samples": "测量采样的总次数",
    "Top states": "显示态数",
    "Maximum basis states shown and exported": "最多显示和导出的基态数量",
    "Temperature": "采样温度",
    "Sampling temperature. Lower values favor the most likely outcomes.": "温度越低，越倾向于抽取概率较高的结果。",
    "Seed": "随机种子",
    "Random seed for shot sampling": "测量采样使用的随机种子",
    "Sampling": "采样方式",
    "Standard": "标准",
    "Triple approx. · Order 4": "Triple 近似采样 · 四阶",
    "Triple approx. · Order 5": "Triple 近似采样 · 五阶",
    "Triple · Sign sampling": "Triple · 符号采样",
    "Wid Step": "Wid 步进",
    "Top states only": "仅显示概率最高的态",
    "Allow estimates": "允许估算",
    "Jump only": "仅跳转",
    "Wid Step · Gate {:,} of {:,}": "Wid 步进 · 第 {:,} 个门，共 {:,} 个门",
    "Wid Step · Reading gate {:,}": "Wid 步进 · 正在读取第 {:,} 个门",
    "Wid Step · Stage {:,} of {:,}": "Wid 步进 · 第 {:,} 阶段，共 {:,} 阶段",
    "No early amplitudes available. Jump only skipped full interference.":
        "未获得提前振幅。“仅跳转”已跳过完整干涉求和。",
    "Preview exceeds workspace": "预览超出工作区容量",
    "Read a saved result or start the oracle and show amplitudes as soon as available.":
        "读取已保存的结果，或启动预言机并在振幅可用时立即显示。",
    "Address only. The oracle produced no shots or amplitudes. {}":
        "仅有地址。预言机未生成测量结果或振幅。{}",
    "Copy jump": "复制跳转值",
    "Copy jump address · {}": "复制跳转地址 · {}",
    "Copy jump · {} · No record": "复制跳转值 · {} · 无记录",
    "Copy Wid amplitudes · {:,} states": "复制 Wid 振幅 · {:,} 个基态",
    "Copy Wid archive · {:,} shots": "复制 Wid 存档 · {:,} 次采样",
    "Wid Step · Amplitudes and ordered shots": "Wid 步进 · 振幅及按顺序保存的采样结果",
    "Wid Step · Early amplitudes · Oracle running": "Wid 步进 · 提前读取的振幅 · 预言机运行中",
    "Wid Step · Top states only": "Wid 步进 · 仅显示概率最高的态",
    "Amplitudes · q[0] first": "指定振幅 · q[0] 在前",
    "Enter full bitstrings such as 0000, 1010 with q[0] first. Separate with commas or spaces. Leave blank for normal sampling.":
        "输入完整比特串，例如 0000, 1010，q[0] 在前，多个比特串用逗号或空格分隔。留空则按原设置采样。",
    "Wid Step · Requested amplitudes · q[0] first · No shots": "Wid 步进 · 指定振幅 · q[0] 在前 · 未采样",
    "Wid Step · Reading {:,} requested amplitudes": "Wid 步进 · 正在读取 {:,} 个指定振幅",
    "{:,} requested amplitudes": "{:,} 个指定振幅",
    "{:,} qubits · {:,} requested amplitudes · {:.1f} ms": "{:,} 个量子比特 · {:,} 个指定振幅 · {:.1f} 毫秒",
    "Copy Wid overlap": "复制 Wid 重叠振幅",
    "Wid Step · Overlap only · |0⟩ on measured wires, |+⟩ on the rest · No bitstring ranking":
        "Wid 步进 · 仅显示重叠振幅 · 已测量位取 |0⟩，其余位取 |+⟩ · 无比特串排名",
    "{:,} qubits · One overlap · {:.1f} ms": "{:,} 个量子比特 · 一个重叠振幅 · {:.1f} 毫秒",
    "Product state": "直积态",
    "Overlap": "重叠振幅",
    "|Overlap|": "重叠振幅的模",
    "|Overlap|²": "重叠振幅模方",
    "Wid Step · Full interference · Gate {:,} of {:,}":
        "Wid 步进 · 完整干涉求和 · 第 {:,} 个门，共 {:,} 个门",
    "Wid Step · Full interference · Block {:,} of 2^{} · May take exponential time":
        "Wid 步进 · 完整干涉求和 · 第 {:,} 块，共 2^{} 块 · 耗时可能呈指数增长",
    "Wid Step · Full interference · Stage {:,} of {:,}":
        "Wid 步进 · 完整干涉求和 · 第 {:,} 阶段，共 {:,} 阶段",
    "Wid Step · Ranked samples · Top states only": "Wid 步进 · 按概率排序的样本 · 仅保存入选态",
    "{:,} ranked states": "按概率排序的 {:,} 个态",
    "{:,} qubits · {:,} ranked states · {:.1f} ms": "{:,} 个量子比特 · 按概率排序的 {:,} 个态 · {:.1f} 毫秒",
    "Born probabilities": "玻恩概率",
    "Copy register": "复制寄存器",
    "Copied Wid register as hexadecimal": "已将 Wid 寄存器复制为十六进制数",
    "Reading Wid register…": "正在读取 Wid 寄存器…",
    "Jump read · {:,} qubits · {:,} bits": "已读取跳转地址 · {:,} 量子比特 · {:,} 位",
    "Jump read · {:,} bits": "已读取跳转地址 · {:,} 位",
    "No shots or amplitudes stored yet. The oracle is running in the background.":
        "尚未存储测量结果或振幅。预言机正在后台运行。",
    "Wid Step · Approximate · Samples ranked by estimated probability":
        "Wid 步进 · 近似结果 · 样本按估算概率排序",
    "Wid Step · Approximate · Shots conditioned on the estimated upper half":
        "Wid 步进 · 近似结果 · 仅从估算概率排名前 50% 的结果中采样",
    "Estimated amplitude": "估算振幅",
    "Estimated phase": "估算相位",
    "Estimated probabilities": "估算概率",
    "Wid register · Hexadecimal": "Wid 寄存器 · 十六进制",
    "Read this integer with Wid Step.": "使用 Wid 步进读取此整数。",
    "Wid endpoint · {:,} bits · {}": "Wid 端点 · {:,} 位 · {}",
    "Wid · Virtual tick 2^{:,} − 1 · {}": "Wid · 虚拟时刻 2^{:,} − 1 · {}",
    "No shots or amplitudes are stored at this position.":
        "此位置未存储测量结果或振幅。",
    "Wid Step · Samples ranked by probability": "Wid 步进 · 样本按概率排序",
    "{:,} qubits · {:,} stored shots · {:.1f} ms": "{:,} 个量子比特 · 已存储 {:,} 次测量 · {:.1f} 毫秒",
    "▶ Run Wid Step": "▶ 运行 Wid 步进",
    "Wid Step failed. {}": "Wid 步进失败。{}",
    "Triple · Exact sampling": "Triple · 精确采样",
    "Triple · Exact Born sampling from circuit gates": "Triple · 根据电路门按玻恩规则精确采样",
    "Triple exact · Current sum · Pass {:,} of 2^{}": "Triple 精确采样 · 当前求和 · 第 {:,} 遍，共 2^{} 遍",
    "Stop sampling": "停止采样",
    "Sampling stopped": "采样已停止",
    "Triple sign sampling · Suffix factors {:,} bytes": "Triple 符号采样 · 后缀因子 {:,} 字节",
    "Approximate sign sampling · {} sweeps per shot": "近似符号采样 · 每次采样扫描 {} 轮",
    "Shots · {:,} projected crossings · {:,} fitted CZ pairs · Fidelity unknown":
        "采样 · 已投影 {:,} 个交叉点 · 已拟合 {:,} 对 CZ 门 · 保真度未知",
    "Sign sampling unavailable · Using local moments": "符号采样不可用 · 使用局部矩",
    SAMPLING_TIP: (
        "精确采样使用电路门，温度须为 1，显示采样次数最多的基态的振幅。"
        "Wid 步进按指定采样次数和随机种子采样，再按概率对不同的样本排序。"
        "“仅显示概率最高的态”最多保存 16 个入选态及其振幅，不保存每次采样的结果。"
        "Wid 步进默认对所有干涉路径求和，耗时可能呈指数增长。启用“允许估算”后会先尝试耦合求逆。"
        "仅显示概率最高的态时可直接返回振幅。对于兼容的电路，Wid 可根据耦合振幅和随机种子重建全部有序采样记录。"
        "若求逆超出可用空间，可使用较低精度、回波重采样或有限路径采样。"
        "有限路径采样仅从估算概率排名前 50% 的结果中抽取样本。采样频率为条件频率，显示的振幅保留原始尺度。"
        "粘贴已完成的 0x 寄存器即可显示已存储的结果。"
        "大规模求和采用流式处理，耗时可能呈指数增长。"
        "Triple 从用于采样的状态读取振幅。若求和规模过大，仍会保留采样结果。"
        "若完整求和需要多次计算，单次投影会近似处理部分相互作用，精度可能较低。"
        "关闭此选项可流式计算完整的和，并预览临时的 |ψ| 估算值。"
        "符号采样使用独立的单次投影方案，即使关闭振幅投影，也可能近似处理部分交叉点。"
        "当边界过宽时，每次采样进行两轮近似扫描。"
    ),
    "Compare with exact simulator": "与精确模拟结果比较",
    "Neural amplitude estimates": "神经网络振幅估算",
    "One-pass projection": "单次投影",
    "One-pass projection · {:,} crossings approximated · Accuracy unknown":
        "单次投影 · 已近似处理 {:,} 个交叉点 · 精度未知",
    "{:,} independent signs · Batches processed {:,}": "{:,} 个独立符号 · 已处理 {:,} 个批次",
    "Triple summed all signs in wire groups": "Triple 已按量子比特分组完成全部符号求和",
    "Stop amplitude sum": "停止振幅求和",
    "Stopping complex sum…": "正在停止复数求和…",
    "Complex sum in progress": "正在进行复数求和",
    "Complex sum stopped": "已停止复数求和",
    "Magnitude preview unavailable. {}": "无法预览振幅大小。{}",
    "Sampler |ψ| preview at unit temperature · Can be highly inaccurate": "温度为 1 时的采样模型 |ψ| 预览 · 误差可能很大",
    "Est. |ψ|": "估算 |ψ|",
    "Est. P": "估算概率",
    "{} elapsed": "已用时 {}",
    "Triple · Batch starts at word {:,}/{:,} · Pass {:,}/{} · Sign {:,}/{:,}":
        "Triple · 本批起始比特串 {:,}/{:,} · 第 {:,}/{} 次 · 符号 {:,}/{:,}",
    "Triple direct amplitudes from learned gates": "Triple 直接从已学习的量子门计算振幅",
    "Triple phase reduction · Estimated absolute amplitude error ≤ {:.3g}":
        "Triple 相位化简 · 估计振幅绝对误差 ≤ {:.3g}",
    "Exact amplitudes up to 12 qubits. Exact probabilities up to 20. Larger runs skip comparison.":
        "最多可比较 12 个量子比特的精确振幅和 20 个量子比特的精确概率。超过范围时跳过比较。",
    "Circuit preview": "电路预览",
    "Circuit diagram": "量子电路图",
    "Reading circuit…": "正在读取电路…",
    "Readout · q{}": "读出 · q{}",
    "Gate {}   {}": "量子门 {}   {}",
    "Zoom out": "缩小",
    "Zoom in": "放大",
    "Reset zoom and scroll": "重置缩放和滚动位置",
    "Collapse or expand preview": "折叠或展开预览",
    "Amplitudes": "振幅",
    "Probabilities": "概率",
    "Observables": "可观测量",
    "State fidelity": "量子态保真度",
    "Squared overlap of the exact and predicted complex states": "精确态与预测态内积的模平方",
    "Classical fidelity": "经典保真度",
    "Squared sum of square roots of the paired probabilities": "将两组对应概率的乘积开平方，求和后再平方",
    "Total variation distance between model and exact probabilities": "模型概率与精确概率之间的总变差距离",
    "Outcomes": "结果种数",
    "Distinct bitstrings observed in sampled shots": "测量所得的不同比特串数量",
    "Runtime": "运行时间",
    "Total wall time for the run, including readout and comparison": "包括读出和比较在内的总耗时",
    "Basis states": "计算基态",
    "Basis state": "计算基态详情",
    "Filter bits": "筛选比特串",
    "Filter basis states": "筛选计算基态",
    "Show all amplitude and phase columns": "显示所有振幅和相位列",
    "Return to compact columns": "恢复精简列",
    "Copy selected bitstring  ·  Ctrl+C": "复制选中的比特串  ·  Ctrl+C",
    "Export CSV": "导出 CSV",
    "Export all displayed states to CSV  ·  Ctrl+E": "将显示的所有量子态导出为 CSV  ·  Ctrl+E",
    "State amplitudes and measurement results": "量子态振幅与测量结果",
    "Basis": "基态",
    "Sampled": "采样频率",
    "Model P": "模型概率",
    "Exact P": "精确概率",
    "Model |ψ|": "模型 |ψ|",
    "Phase": "相位",
    "Model amplitude": "模型振幅",
    "Exact amplitude": "精确振幅",
    "Exact |ψ|": "精确 |ψ|",
    "Exact phase": "精确相位",
    "Neural ψ (estimate)": "神经网络估算振幅 ψ",
    "Double-click for state details": "双击查看量子态详情",
    "Exact": "精确值",
    "Qubit {}": "量子比特 {}",
    "{:,} shots": "测量 {:,} 次",
    "Running circuit…": "正在运行电路…",
    "Ready to simulate": "准备就绪",
    "Results will appear here.": "结果将显示在这里。",
    "Run a circuit to explore its quantum states.": "运行电路，查看量子态。",
    "Model |ψ|  ·  phase color": "模型 |ψ|  ·  颜色表示相位",
    "Unsaved circuit": "电路尚未保存",
    "Save your edits before continuing?": "是否先保存更改再继续？",
    "Save": "保存",
    "Discard": "放弃更改",
    "Cancel": "取消",
    "Open circuit": "打开电路",
    "Save circuit as": "电路另存为",
    "OpenQASM (*.qasm *.qasm3);;All files (*)": "OpenQASM (*.qasm *.qasm3);;所有文件 (*)",
    "Cannot open circuit": "无法打开电路",
    "Cannot save circuit": "无法保存电路",
    "Checking OpenQASM…": "正在检查 OpenQASM…",
    "Check circuit syntax": "请检查电路语法",
    "Enter OpenQASM to preview a circuit.": "输入 OpenQASM 代码即可预览电路。",
    "Check the editor and validate your circuit.": "请检查编辑器中的代码并验证电路。",
    "OpenQASM validation": "验证 OpenQASM",
    "Empty circuit": "电路为空",
    "{:,} qubit{}   ·   {:,} gate{}": "{0:,} 个量子比特   ·   {2:,} 个量子门",
    "{:,}q  ·  {} of {:,} gates": "{:,} 个量子比特  ·  显示 {} / {:,} 个量子门",
    "Valid OpenQASM {}   ·   {:,} qubits   ·   {:,} primitive gates   ·   {:,} macros":
        "OpenQASM {} 验证通过   ·   {:,} 个量子比特   ·   {:,} 个基本门   ·   {:,} 个宏",
    "Checkpoint not found. Using an untrained model.": "未找到检查点，已使用未训练的模型。",
    "Untrained model ready. Load a checkpoint or use Quick train.": "未训练的模型已就绪。请加载检查点或使用快速训练。",
    "Ready to run": "可以运行",
    "Ready": "就绪",
    "Untrained model": "未训练的模型",
    "Quick-trained model": "快速训练的模型",
    "{:,} parameters   ·   {} layers   ·   {} heads   ·   {} branches":
        "{:,} 个参数   ·   {} 层   ·   {} 个注意力头   ·   {} 个分支",
    "{:,} steps   ·   {}–{} qubits   ·   Up to {} gates":
        "{:,} 步   ·   {}–{} 个量子比特   ·   最多 {} 个量子门",
    "In-memory model": "内存中的模型",
    "Quick training completed in memory   ·   {:,} steps": "已在内存中完成快速训练   ·   {:,} 步",
    "Manage model  ·  Ctrl+M": "管理模型  ·  Ctrl+M",
    "{:,} parameters   ·   {}": "{:,} 个参数   ·   {}",
    "Model and device": "模型和设备",
    "Active model": "当前模型",
    "No model loaded": "尚未加载模型",
    "Checkpoint": "检查点",
    "Select a trusted .pt file": "请选择可信的 .pt 文件",
    "Checkpoint file": "检查点文件",
    "Choose checkpoint": "选择检查点",
    "PyTorch (*.pt);;All files (*)": "PyTorch (*.pt);;所有文件 (*)",
    "Browse": "浏览",
    "Device": "设备",
    "CUDA is unavailable on this machine.": "此设备不支持 CUDA。",
    "Choose an existing checkpoint file.": "请选择有效的检查点文件。",
    "Load checkpoint": "加载检查点",
    "In-memory actions": "内存中操作",
    "Quick train updates the active model for 16 epochs, then runs the circuit.":
        "快速训练会对当前模型训练 16 轮，然后运行电路。",
    "New model": "新建模型",
    "Initialize a new untrained model on the selected device": "在所选设备上初始化未训练的模型",
    "Quick train": "快速训练",
    "Train the active model in memory on its current device": "在当前设备的内存中训练当前模型",
    "Close": "关闭",
    "Studio guide": "使用指南",
    "Select a preset or open a QASM file. Use the model control in the header to load a checkpoint, create a fresh model or start quick training.":
        "选择预设电路或打开 QASM 文件。使用顶部的模型按钮可加载检查点、新建模型或开始快速训练。",
    "The preview shows up to 256 primitive gates. Hover over a gate to see its operands. Drag the panel dividers to resize the workspace.":
        "预览最多显示 256 个基本门。将鼠标悬停在门上可查看操作对象。拖动面板分隔线可调整工作区大小。",
    "Select a bar to locate its basis state. Double-click a row for full values. Model P is the squared amplitude magnitude. Sampled frequencies come from shot counts and can differ from neural predictions.":
        "单击柱形可定位对应的计算基态，双击表格行可查看完整数值。模型概率是振幅的模平方。采样频率来自测量计数，可能与神经网络的预测不同。",
    "Standard mode shows full amplitudes through 12 qubits and exact probabilities through 20. Above 12 qubits it normalizes amplitudes over a sampled subset. Triple approximate modes keep the original scale for each available amplitude.":
        "标准模式最多显示 12 个量子比特的全部振幅和 20 个量子比特的精确概率。超过 12 个量子比特时，振幅按采样子集归一化。Triple 近似采样模式保留可用振幅的原始尺度。",
    "Keyboard shortcuts": "键盘快捷键",
    "Open / Save as / Find": "打开 / 另存为 / 查找",
    "Previous run": "上次运行",
    "The circuit, settings or model changed. Run again to refresh results.": "电路、设置或模型已更改。请重新运行以刷新结果。",
    "Showing the current run": "当前运行结果",
    "Shots must be at least one.": "测量次数至少为 1。",
    "Check the value for {}.": "请检查“{}”的值。",
    "Preparing circuit…": "正在准备电路…",
    "Preparing teacher circuits…": "正在准备参考电路…",
    "Sampling   ·   {:,} / {:,} shots": "正在采样   ·   {:,} / {:,} 次测量",
    "Evolving   ·   {:,} / {:,} gates   ·   {:,.0f} gates/s   {}": "正在演化   ·   {:,} / {:,} 个量子门   ·   {:,.0f} 个门/秒   {}",
    "{:.0%}   ·   {} elapsed   ·   ETA {}": "{:.0%}   ·   已用 {}   ·   剩余约 {}",
    "Loaded {}": "已加载 {}",
    "Opened {}": "已打开 {}",
    "Saved {}": "已保存 {}",
    "Loading {}…": "正在加载 {}…",
    "Quick training complete": "快速训练完成",
    "Check the circuit": "请检查电路",
    "Task failed": "任务失败",
    "OpenQASM error": "OpenQASM 错误",
    "Studio error": "工作室错误",
    "Run complete": "运行完成",
    "Model amplitudes are normalized over a sampled subset.": "模型振幅已按采样子集归一化。",
    "Use Standard sampling for this view.": "此视图需要使用标准采样。",
    "Run complete   ·   {:,} qubits   ·   {:,} gates   ·   {:,} shots":
        "运行完成   ·   {:,} 个量子比特   ·   {:,} 个量子门   ·   测量 {:,} 次",
    "Copied the full bitstring": "已复制完整比特串",
    "Export basis states": "导出计算基态",
    "Exported {} states to {}": "已将 {} 个量子态导出到 {}",
    "Export failed": "导出失败",
    # Worker messages. The English representation is also used for CSV exports.
    "Building 160 teacher circuits (2-6 qubits) for quick training ...": "正在为快速训练生成 160 个参考电路（2–6 个量子比特）…",
    "Quick Train ep {}/{} CE={:.3f}": "快速训练 第 {}/{} 轮 交叉熵={:.3f}",
    "Parsing OpenQASM ...": "正在解析 OpenQASM…",
    "outside trained range ({}q, {}g)": "超出训练范围（{} 个量子比特，{} 个量子门）",
    "Triple used ideal phase cancellation. Estimated upper bound on off-target probability before neural readout is {:.6g}.":
        "Triple 使用了理想相位抵消。神经网络读出前，非目标态的概率上限估计为 {:.6g}。",
    "Triple direct sampling · Parity readout": "Triple 直接采样 · 奇偶校验读出",
    "Triple approximate sampling · Order {} · Fidelity unknown": "Triple 近似采样 · {} 阶 · 保真度未知",
    "Triple · Direct Born sampling from fitted gates": "Triple · 根据拟合量子门的玻恩概率直接采样",
    "Coherent parity · Peak parity rank {}": "相干奇偶校验 · 峰值秩 {}",
    "Householder QR · {} crossings · Peak columns {}": "豪斯霍尔德 QR 分解 · {} 个跨块连接 · 最大列数 {}",
    "Global parity": "全局奇偶校验",
    "Widest rotation spans {} wire{}": "最宽的旋转操作覆盖 {0} 个量子比特",
    "Max per-register operator error bound {:.3g}": "各寄存器中最大的算符误差上限为 {:.3g}",
    "Local moments with {} global parity check{}": "局部矩和 {0} 个全局奇偶校验",
    "Workspace limited to {:,} groups up to order {}": "受工作区限制，保留 {:,} 组，最高 {} 阶",
    "Layer groups up to {} wires · Max local residual {:.2g}": "每层每组最多 {} 个量子比特 · 最大局部残差 {:.2g}",
    "Local conditional probabilities": "局部条件概率",
    "{} local distributions projected onto the probability simplex": "已将 {} 个局部分布投影到概率单纯形",
    "Estimating complex amplitudes with the neural network …": "正在使用神经网络估算复振幅…",
    "Neural estimates unavailable": "无法获得神经网络估算值",
    "Triple streamed {:,} sign passes": "Triple 分 {:,} 次流式计算符号求和",
    "Triple sign sum exceeds the requested work limit. Use triple_sign_plan to read individual contributions.":
        "Triple 符号求和超出计算量上限。可使用 triple_sign_plan 读取单项贡献。",
    "Triple learned sign corrections · Peak width {} · Amplitude accuracy unknown":
        "Triple 学习的符号修正 · 峰值宽度 {} · 振幅准确度未知",
    "Triple parity sum exceeds the workspace. No complete amplitude is available.":
        "Triple 奇偶求和超出工作空间，无法提供完整的振幅。",
    "Triple parity sum · Max per-register operator error bound {:.3g}":
        "Triple 奇偶求和 · 各寄存器算符误差上界的最大值为 {:.3g}",
    "Triple regrouping · Additional rounding error ≤ {:.3g}":
        "Triple 旋转重组 · 额外舍入误差 ≤ {:.3g}",
    "Computing Triple amplitudes for displayed states …": "正在使用 Triple 计算所显示量子态的振幅…",
    "Amplitudes unavailable": "无法获得振幅",
    "Amplitudes unavailable. {}": "无法获得振幅。{}",
    "Enable neural amplitude estimates to stream the complex sum.":
        "启用神经网络振幅估算，以流式方式进行复数求和。",
    "Absolute amplitudes": "绝对振幅",
    "Amplitudes from the completed Householder basis": "使用完整的豪斯霍尔德基计算振幅",
    "Triple · Direct Born sampling from learned gates": "Triple · 从学习到的量子门直接进行玻恩采样",
    "Coherent readout · {} shared signs": "相干读出 · {} 个共享符号",
    "Coherent readout · One shared sign": "相干读出 · 1 个共享符号",
    "Absolute amplitudes from fitted gates": "由拟合量子门计算的绝对振幅",
    "exact statevector skipped (n={} > 20)": "已跳过精确态矢量计算（n={} > 20）",
    "Triple sampling failed. {}": "Triple 采样失败。{}",
    # Tk compatibility view
    "SMQLLM Quantum Studio — Neural Gate Evolution & Amplitude Inspector (H160°)": "SMQLLM 量子工作室 — 神经网络量子门演化与振幅分析（H160°）",
    "◆ SMQLLM QUANTUM STUDIO  |  O(log G) Neural Gate Evolution & Amplitude Analyzer":
        "◆ SMQLLM 量子工作室  |  O(log G) 神经网络量子门演化与振幅分析",
    "No model loaded — load a .pt checkpoint or click 'Init Neural Model'.": "尚未加载模型。请加载 .pt 检查点或单击“初始化模型”。",
    "Ready (Hue 160° Emerald Theme).": "就绪（翡翠绿主题）。",
    "Amplitudes: — | Fidelity: — | TVD: —": "振幅 — | 保真度 — | TVD —",
    "Gates: 0 / 0 (0.0%)  |  Speed: — gates/s  |  Elapsed: 0.0s  |  ETA: —": "量子门 0 / 0 (0.0%)  |  速度 — 个门/秒  |  已用 0.0s  |  剩余 —",
    "Neural Quantum Model & Checkpoint": "神经网络量子模型与检查点",
    "Checkpoint:": "检查点",
    "Browse...": "浏览…",
    "Device:": "设备",
    "Load .pt": "加载 .pt",
    "Init Neural Model": "初始化模型",
    "Quick Train (16 ep)": "快速训练（16 轮）",
    "Simulation & Amplitude Readout Controls": "模拟与振幅读出设置",
    "Shots:": "测量次数",
    "Temperature:": "采样温度",
    "Seed:": "随机种子",
    "Top States:": "显示态数",
    "Validate QASM": "验证 QASM",
    "▶ Evolve & Compute Amplitudes": "▶ 演化并计算振幅",
    "▶ Sample & Show Amplitudes": "▶ 采样并显示振幅",
    "Export CSV...": "导出 CSV…",
    "OpenQASM Circuit": "OpenQASM 电路",
    "Preset:": "预设",
    "Open .qasm...": "打开 .qasm…",
    "Save .qasm...": "保存 .qasm…",
    "Clear": "清空",
    "Quantum State Amplitudes (ψ = |ψ| e^{iφ}) & Probabilities": "量子态振幅（ψ = |ψ| e^{iφ}）与概率",
    "Basis |x⟩": "基态 |x⟩",
    "Sampled P": "采样频率",
    "LLM Amp ψ (Re + Im i)": "模型振幅 ψ（实部 + 虚部 i）",
    "LLM |ψ|": "模型 |ψ|",
    "LLM Phase φ": "模型相位 φ",
    "LLM |ψ|²": "模型 |ψ|²",
    "Exact Amp ψ (Re + Im i)": "精确振幅 ψ（实部 + 虚部 i）",
    "Exact |ψ|²": "精确 |ψ|²",
    "Quantum State Visualization": "量子态可视化",
    "View Mode:": "视图",
    "Amplitudes |ψ| & Phase φ (H160° Wheel)": "振幅 |ψ| 与相位 φ（色轮）",
    "Born Probabilities |ψ|² & Shots": "玻恩概率 |ψ|² 与测量频率",
    "Latent Qubit Observables ⟨X⟩, ⟨Y⟩, ⟨Z⟩, ⟨ZZ⟩": "可观测量 ⟨X⟩、⟨Y⟩、⟨Z⟩、⟨ZZ⟩",
    "Loaded preset '{}'.": "已加载预设“{}”。",
    "Select SMQLLM Checkpoint": "选择 SMQLLM 检查点",
    "PyTorch checkpoint": "PyTorch 检查点",
    "All files": "所有文件",
    "Open OpenQASM File": "打开 OpenQASM 文件",
    "Save OpenQASM File": "保存 OpenQASM 文件",
    "Saved QASM to {}": "已将 QASM 保存到 {}",
    "Cannot read file": "无法读取文件",
    "Valid OpenQASM {}: {} qubit(s), {} custom macro(s), {:,} primitive gate(s).":
        "OpenQASM {} 验证通过，共 {} 个量子比特、{} 个自定义宏、{:,} 个基本门。",
    "QASM Validation Error": "QASM 验证错误",
    "Active Neural Model: {:,} params (d={}, branches={}) | O(log G) Parallel Scan | device: {}":
        "当前神经网络模型有 {:,} 个参数（维度 {}，分支数 {}） | O(log G) 并行扫描 | 设备 {}",
    "Initialized fresh neural model. Click 'Quick Train' or 'Evolve & Compute Amplitudes'.":
        "模型已初始化。请单击“快速训练”或“演化并计算振幅”。",
    "Select an existing checkpoint (.pt) file first.": "请先选择有效的检查点文件（.pt）。",
    "CUDA is not available; switching to CPU.": "CUDA 不可用，正在切换到 CPU。",
    "Loading checkpoint {} ...": "正在加载检查点 {}…",
    "Quick-training neural gate evolution on teacher circuits ...": "正在使用参考电路快速训练量子门演化模型…",
    "Invalid Parameters": "参数无效",
    "Shots, Temperature, Seed, and Top States must be valid numbers.": "请输入有效的测量次数、采样温度、随机种子和显示态数。",
    "Parsing QASM & preparing gate stream ...  |  ETA: calculating...": "正在解析 QASM 并准备量子门序列…  |  正在估算剩余时间…",
    "Evolving quantum circuit via O(log G) neural scan ...": "正在通过 O(log G) 神经网络扫描演化量子电路…",
    "Loaded Checkpoint: {:,} params | trained on {}–{}q, up to {} gates | steps: {} | device: {}":
        "已加载检查点，共 {:,} 个参数 | 训练范围 {}–{} 个量子比特，最多 {} 个门 | 训练步数 {} | 设备 {}",
    "Checkpoint loaded. Ready to evolve QASM and inspect amplitudes.": "检查点已加载。可以运行 QASM 电路并查看振幅。",
    "Quick-Trained Neural Model: {:,} params | steps: {} | device: {}": "快速训练的模型，共 {:,} 个参数 | 训练步数 {} | 设备 {}",
    "Quick training complete! Click '▶ Evolve & Compute Amplitudes' to test.": "快速训练完成！单击“▶ 演化并计算振幅”进行测试。",
    "Gates: {:,} / {:,} ({:5.1f}%)  |  {} gates/s  |  Elapsed: {}  |  ETA: {}":
        "量子门 {:,} / {:,} ({:5.1f}%)  |  {} 个门/秒  |  已用 {}  |  剩余约 {}",
    "Sampling readout: {:,}/{:,} ({:.0f}%)": "正在采样读出 {:,}/{:,} ({:.0f}%)",
    "Gates: {:,} / {:,} (100.0%)  |  {} gates/s  |  Total: {}  |  ETA: 0.0s (Complete)":
        "量子门 {:,} / {:,} (100.0%)  |  {} 个门/秒  |  共用时 {}  |  已完成",
    "QASM error": "QASM 错误",
    "QASM Error": "QASM 错误",
    "Error": "错误",
    "Execution Error": "执行错误",
    "Classical Fidelity: {:.4f}  |  State Overlap |⟨ψ_exact|ψ_LLM⟩|²: {:.4f}  |  TVD: {:.4f}  |  {:.1f} ms":
        "经典保真度 {:.4f}  |  量子态保真度 {:.4f}  |  TVD {:.4f}  |  {:.1f} ms",
    "{} Qubits  |  {:,} Gates  |  {:.1f} ms": "{} 个量子比特  |  {:,} 个量子门  |  {:.1f} ms",
    "Executed {} qubits, {:,} gates in {:.1f} ms ({} distinct sampled states)":
        "已运行 {} 个量子比特、{:,} 个量子门，耗时 {:.1f} ms（采样得到 {} 种不同的状态）",
    "TVD = {:.4f}  |  Overlap = {:.4f}": "TVD = {:.4f}  |  态重叠 = {:.4f}",
    "Note: {}": "提示：{}",
    "Amplitude Magnitude |ψ(x)| & Quantum Phase φ = arg(ψ)  [Bar Fill = Phase Angle, Dial = Phasor e^{iφ}]":
        "振幅模 |ψ(x)| 与量子相位 φ = arg(ψ)  [柱形颜色表示相位角，表盘表示相量 e^{iφ}]",
    "Sampled shot frequencies": "采样频率",
    "Born Probabilities |ψ(x)|² & Sampled Shot Frequencies": "玻恩概率 |ψ(x)|² 与采样频率",
    "Neural Latent Qubit Observables ⟨X_q⟩, ⟨Y_q⟩, ⟨Z_q⟩, ⟨Z_q Z_{q+1}⟩ ∈ [-1, +1]":
        "模型预测的可观测量 ⟨X_q⟩、⟨Y_q⟩、⟨Z_q⟩、⟨Z_q Z_{q+1}⟩ ∈ [-1, +1]",
    "Export Amplitudes & Probabilities CSV": "将振幅与概率导出为 CSV",
    "Exported amplitudes & probabilities to {}": "已将振幅与概率导出到 {}",
}


def chinese(text):
    if isinstance(text, Message):
        return text.zh
    # Some buttons use leading spaces for the gap between icon and text.
    key = text.lstrip()
    return text[:len(text) - len(key)] + ZH_CN[key] if key in ZH_CN else text


class Message(str):
    """English for logs/exports, with a display translation for live switching."""

    def __new__(cls, template, *values):
        en = template.format(*values) if values else template
        obj = super().__new__(cls, en)
        # Ordinary values (paths, user text, gate labels) are never translated.
        args = [v.zh if isinstance(v, Message) else v for v in values]
        obj.zh = chinese(template).format(*args) if args else chinese(template)
        return obj


def joined(separator, parts):
    result = Message(separator.join(parts))
    result.zh = separator.join(chinese(part) for part in parts)
    return result


class UiLanguage:
    """Keep only the current source text per widget property, local to one window."""

    def __init__(self):
        self.index = 0
        self._bindings = {}

    def __call__(self, text):
        return chinese(text) if self.index else str(text)

    def bind(self, setter, text):
        self._bindings[setter] = text
        setter(self(text))

    def select(self, index):
        self.index = index
        for setter, text in self._bindings.items():
            setter(self(text))
