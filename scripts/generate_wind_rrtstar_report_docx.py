from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
VENDOR = ROOT / ".vendor_docx"
if str(VENDOR) not in sys.path:
    sys.path.insert(0, str(VENDOR))

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.style import WD_STYLE_TYPE
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_LINE_SPACING
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor


OUTPUT_PATH = ROOT / "开题报告-4.2风场扰动下的改进RRT星算法设计.docx"


def set_run_font(run, ascii_font: str, east_asia_font: str, size_pt: float, *, bold: bool = False, italic: bool = False):
    run.font.name = ascii_font
    run._element.rPr.rFonts.set(qn("w:ascii"), ascii_font)
    run._element.rPr.rFonts.set(qn("w:hAnsi"), ascii_font)
    run._element.rPr.rFonts.set(qn("w:eastAsia"), east_asia_font)
    run.font.size = Pt(size_pt)
    run.font.bold = bold
    run.font.italic = italic


def set_paragraph_format(paragraph, *, first_line_cm: float = 0.0, before_pt: float = 0.0, after_pt: float = 8.0, line_multiple: float = 1.5):
    fmt = paragraph.paragraph_format
    fmt.first_line_indent = Cm(first_line_cm) if first_line_cm else None
    fmt.space_before = Pt(before_pt)
    fmt.space_after = Pt(after_pt)
    fmt.line_spacing_rule = WD_LINE_SPACING.MULTIPLE
    fmt.line_spacing = line_multiple


def add_page_number(paragraph):
    run = paragraph.add_run()
    fld_char_begin = OxmlElement("w:fldChar")
    fld_char_begin.set(qn("w:fldCharType"), "begin")
    instr_text = OxmlElement("w:instrText")
    instr_text.set(qn("xml:space"), "preserve")
    instr_text.text = " PAGE "
    fld_char_end = OxmlElement("w:fldChar")
    fld_char_end.set(qn("w:fldCharType"), "end")
    run._r.append(fld_char_begin)
    run._r.append(instr_text)
    run._r.append(fld_char_end)


def configure_document(document: Document) -> None:
    section = document.sections[0]
    section.top_margin = Cm(2.54)
    section.bottom_margin = Cm(2.54)
    section.left_margin = Cm(2.54)
    section.right_margin = Cm(2.54)
    section.header_distance = Cm(1.25)
    section.footer_distance = Cm(1.25)

    styles = document.styles

    normal = styles["Normal"]
    normal.font.name = "Times New Roman"
    normal._element.rPr.rFonts.set(qn("w:eastAsia"), "宋体")
    normal.font.size = Pt(12)
    normal.paragraph_format.line_spacing_rule = WD_LINE_SPACING.MULTIPLE
    normal.paragraph_format.line_spacing = 1.5
    normal.paragraph_format.space_after = Pt(8)

    if "Report Title" not in styles:
        title_style = styles.add_style("Report Title", WD_STYLE_TYPE.PARAGRAPH)
    else:
        title_style = styles["Report Title"]
    title_style.base_style = styles["Normal"]
    title_style.font.name = "Times New Roman"
    title_style._element.rPr.rFonts.set(qn("w:eastAsia"), "黑体")
    title_style.font.size = Pt(16)
    title_style.font.bold = True
    title_style.font.color.rgb = RGBColor(0x00, 0x00, 0x00)
    title_style.paragraph_format.space_before = Pt(0)
    title_style.paragraph_format.space_after = Pt(12)
    title_style.paragraph_format.line_spacing_rule = WD_LINE_SPACING.MULTIPLE
    title_style.paragraph_format.line_spacing = 1.3

    for style_name, size, east_font in [
        ("Heading 1", 14, "黑体"),
        ("Heading 2", 13, "黑体"),
    ]:
        style = styles[style_name]
        style.font.name = "Times New Roman"
        style._element.rPr.rFonts.set(qn("w:eastAsia"), east_font)
        style.font.size = Pt(size)
        style.font.bold = True
        style.font.color.rgb = RGBColor(0x00, 0x00, 0x00)
        style.paragraph_format.space_before = Pt(12)
        style.paragraph_format.space_after = Pt(6)
        style.paragraph_format.line_spacing_rule = WD_LINE_SPACING.MULTIPLE
        style.paragraph_format.line_spacing = 1.3

    header_para = section.header.paragraphs[0]
    header_para.alignment = WD_ALIGN_PARAGRAPH.CENTER
    header_run = header_para.add_run("开题报告算法设计稿")
    set_run_font(header_run, "Times New Roman", "宋体", 9)

    footer_para = section.footer.paragraphs[0]
    footer_para.alignment = WD_ALIGN_PARAGRAPH.CENTER
    add_page_number(footer_para)


def add_body_paragraph(document: Document, text: str) -> None:
    paragraph = document.add_paragraph(style="Normal")
    set_paragraph_format(paragraph, first_line_cm=0.74, after_pt=8, line_multiple=1.5)
    run = paragraph.add_run(text)
    set_run_font(run, "Times New Roman", "宋体", 12)


def add_formula(document: Document, formula: str) -> None:
    paragraph = document.add_paragraph(style="Normal")
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    set_paragraph_format(paragraph, before_pt=4, after_pt=4, line_multiple=1.2)
    run = paragraph.add_run(formula)
    set_run_font(run, "Cambria Math", "Cambria Math", 12, italic=True)


def add_bullet(document: Document, text: str) -> None:
    paragraph = document.add_paragraph(style="Normal")
    set_paragraph_format(paragraph, after_pt=4, line_multiple=1.4)
    fmt = paragraph.paragraph_format
    fmt.left_indent = Cm(0.74)
    fmt.first_line_indent = Cm(-0.5)
    run = paragraph.add_run(f"• {text}")
    set_run_font(run, "Times New Roman", "宋体", 12)


def build_document() -> Document:
    document = Document()
    configure_document(document)

    title = document.add_paragraph(style="Report Title")
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    title_run = title.add_run("4.2 风场扰动下的改进RRT*算法设计")
    set_run_font(title_run, "Times New Roman", "黑体", 16, bold=True)

    intro = (
        "针对传统RRT*算法在扰动环境下仅以几何长度作为优化目标、难以反映实际飞行代价的问题，"
        "本文基于当前二维风场对比实验程序中的风场感知RRT*实现，构建一套适用于开题报告的算法设计方案。"
        "该方法在保留RRT*随机采样、最优父节点选择与局部重连机制的基础上，将顺风、逆风和侧风影响显式引入边代价评估过程，"
        "使路径搜索目标由几何最短转变为综合扰动代价最优。"
    )
    add_body_paragraph(document, intro)

    document.add_paragraph("4.2.1 传统RRT*算法局限性分析", style="Heading 1")
    add_body_paragraph(
        document,
        "传统RRT*算法通过在自由空间内随机采样生成候选节点，并利用最优父节点选择与邻域重连机制逐步逼近最优路径。"
        "设路径点序列为 P = {x0, x1, ..., xn}，其中 x0 为起点，xn 为终点，则传统RRT*通常以路径段欧氏距离和作为总代价。"
        "该建模方式适用于静态、无扰动环境，但在低空飞行、城市通道或存在显著风场偏移的场景中，几何最短路径并不一定对应能耗最低或扰动最小的飞行路线。"
    )
    add_formula(document, "J_RRT*(P) = Σ(i=0→n-1) ||x(i+1) - x(i)||")
    add_body_paragraph(
        document,
        "当路径穿越逆风区域时，飞行器需要付出更大的推进代价；当路径位于强侧风带时，又会面临更明显的航迹偏移风险。"
        "因此，仅依赖几何长度进行评价会削弱RRT*对真实飞行环境的适应能力。"
    )

    document.add_paragraph("4.2.2 二维风场扰动建模方法", style="Heading 1")
    add_body_paragraph(
        document,
        "在二维栅格地图中，任意位置 x = (x, y) 处定义风场矢量 w(x) = [wx(x, y), wy(x, y)]^T。"
        "为与当前程序保持一致，二维风场由全局基准风与若干局部扰动层叠加构成，其中局部区域可表现为顺风增强、中心扰动或通道助推。"
        "对于路径中的任一边 ei = (xi, x(i+1))，算法在该边上进行离散采样，并对采样点处风矢量进行平均，从而获得边段平均风场。"
    )
    add_formula(document, "w̄(i) = (1 / m) Σ(k=1→m) w(x(i)^(k))")
    add_body_paragraph(
        document,
        "该建模方法不改变栅格障碍物表达方式，只在边代价评估阶段引入风场信息，因此能够以较小改动复用RRT*原有的采样搜索框架。"
        "同时，平均风场采样方式兼顾了局部扰动的累积影响与算法实现的简洁性，适合作为开题阶段的二维验证模型。"
    )

    document.add_paragraph("4.2.3 风场感知代价函数设计", style="Heading 1")
    add_body_paragraph(
        document,
        "设边 ei 的方向向量为 d(i) = x(i+1) - x(i)，单位方向向量为 d̂(i) = d(i) / ||d(i)||。"
        "将平均风矢量沿边方向分解，可得到风场在路径切向上的投影。依据投影方向，进一步定义顺风、逆风与侧风分量。"
    )
    add_formula(document, "w∥(i) = w̄(i) · d̂(i)")
    add_formula(document, "w_head(i) = max(0, -w∥(i))")
    add_formula(document, "w_tail(i) = max(0,  w∥(i))")
    add_formula(document, "w_cross(i) = ||w̄(i) - w∥(i) d̂(i)||")
    add_body_paragraph(
        document,
        "结合当前二维实现，单条边的综合代价由路径长度代价、逆风代价、侧风代价以及顺风收益组成，"
        "其中不再将转向代价和飞行时间代价作为核心优化项写入目标函数。"
    )
    add_formula(document, "J(i) = α L(i) + β w_head(i) L(i) + γ w_cross(i) L(i) - δ w_tail(i) L(i)")
    add_formula(document, "J(P) = Σ(i=0→n-1) J(i)")
    add_body_paragraph(
        document,
        "式中，L(i) 表示边长，α 表示长度权重，β 表示逆风惩罚权重，γ 表示侧风惩罚权重，δ 表示顺风收益权重。"
        "与程序中的代价项对应关系分别为 length_cost、headwind_cost、crosswind_cost 和 tailwind_credit。"
        "该设计使算法在面对不利风场区域时会主动规避，同时保留对有利顺风通道的利用能力。"
    )

    document.add_paragraph("4.2.4 改进RRT*算法流程设计", style="Heading 1")
    add_body_paragraph(
        document,
        "改进算法仍沿用RRT*“随机采样—最近邻扩展—最优父节点选择—邻域重连—终点连接”的主流程，"
        "但在与节点连接相关的每一次代价比较中，都采用含风场扰动项的边代价函数。"
    )
    add_formula(document, "C(x_parent) + J(x_parent, x_new)")
    add_formula(document, "C(x_new) + J(x_new, x_near) < C(x_near)")
    add_formula(document, "C(x_new) + J(x_new, x_goal)")
    add_body_paragraph(
        document,
        "其中，第一式用于最优父节点选择，第二式用于局部重连判断，第三式用于终点连接后的总代价评估。"
        "由于改进只发生在代价评估层，因此算法仍继承了RRT*渐近最优的基本特征，同时增强了对环境扰动的表达能力。"
    )
    add_body_paragraph(
        document,
        "图4-x 改进RRT*算法流程图说明：算法首先输入二维栅格地图、起点、终点、障碍物分布以及风场信息；"
        "随后在自由空间中随机采样，搜索当前树中距离采样点最近的节点，并沿该方向生成新节点；"
        "若新边通过碰撞检测，则在邻域内计算所有候选父节点到新节点的累计总代价，并根据风场感知代价函数选择最优父节点；"
        "新节点加入树后，再次遍历邻域节点，判断其是否可以通过新节点获得更低总代价，若满足条件则执行重连；"
        "最后检测新节点与终点之间的可达性并更新当前最优路径，直至达到采样上限或满足停止条件，输出综合代价最优路径。"
    )
    add_bullet(document, "步骤1：输入二维地图、起终点、障碍物信息和风场参数。")
    add_bullet(document, "步骤2：执行随机采样并搜索最近邻节点。")
    add_bullet(document, "步骤3：生成新节点并进行碰撞检测。")
    add_bullet(document, "步骤4：计算边段平均风场，分解为顺风、逆风和侧风分量。")
    add_bullet(document, "步骤5：基于综合代价选择最优父节点。")
    add_bullet(document, "步骤6：对邻域节点执行重连优化。")
    add_bullet(document, "步骤7：检测终点连接并更新最优路径。")
    add_bullet(document, "步骤8：达到终止条件后输出综合代价最优路径。")

    document.add_paragraph("4.2.5 算法特点与创新点", style="Heading 1")
    add_body_paragraph(
        document,
        "相较于传统RRT*，本文方法的核心创新在于将环境风场显式引入路径规划代价模型中，使得路径评价标准由“几何最短”转向“综合扰动代价最优”。"
        "这种改进并未破坏RRT*原有的算法结构，而是通过替换边代价评估机制，使父节点选择、局部重连和终点连接全过程都具备风场感知能力。"
    )
    add_bullet(document, "创新点1：建立二维风场采样与边段平均风场计算机制，为采样式规划算法引入环境扰动信息。")
    add_bullet(document, "创新点2：将顺风收益、逆风惩罚和侧风惩罚统一纳入边代价表达式，增强路径代价的物理意义。")
    add_bullet(document, "创新点3：在不改动RRT*主框架的前提下完成风场感知增强，便于与传统算法进行公平对比。")
    add_bullet(document, "创新点4：为后续扩展到三维城市风场、低空无人机航迹优化和复杂扰动环境规划提供二维验证基础。")

    document.add_paragraph("4.2.6 实验设计与结果分析过渡说明", style="Heading 1")
    add_body_paragraph(
        document,
        "为验证所提算法的有效性，后续实验将以传统RRT*作为基线方法，以风场感知RRT*作为改进方法，在相同地图、相同起终点以及相同采样参数条件下开展对比。"
        "实验重点关注路径长度、综合代价、搜索时间以及路径在风场分布中的空间位置差异。"
    )
    add_body_paragraph(
        document,
        "通过对比分析可以观察传统RRT*与改进RRT*在路径选择策略上的区别：前者更偏向几何最短路线，后者则倾向于规避高逆风和高侧风区域、利用相对有利的顺风通道。"
        "因此，即使改进算法在个别场景下得到的几何路径略长，其综合扰动代价仍可能更低，更能体现实际飞行任务中的环境适应性和工程合理性。"
    )
    add_body_paragraph(
        document,
        "上述实验设计能够为下一章节的结果分析提供自然衔接，并支撑本文关于风场扰动建模有效性与改进RRT*适用性的论证。"
    )

    return document


def main() -> None:
    document = build_document()
    document.save(OUTPUT_PATH)
    print(f"saved: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
