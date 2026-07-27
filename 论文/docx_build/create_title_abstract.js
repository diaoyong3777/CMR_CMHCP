const fs = require("fs");
const path = require("path");
const {
  AlignmentType,
  Document,
  Packer,
  Paragraph,
  TextRun,
} = require("docx");

const paperPath = path.resolve(__dirname, "..", "论文.md");
const outputPath = path.resolve(__dirname, "..", "标题作者摘要_刁勇.docx");
const markdown = fs.readFileSync(paperPath, "utf8");

function requireMatch(pattern, label) {
  const match = markdown.match(pattern);
  if (!match) {
    throw new Error(`无法从论文.md中提取${label}`);
  }
  return match[1].trim();
}

const title = requireMatch(/^#\s+(.+)$/m, "标题");
const titleLine2 = "Classification and Projection?";
const titleLine1 = title.endsWith(titleLine2)
  ? title.slice(0, -titleLine2.length).trim()
  : title;
const chineseAbstract = requireMatch(
  /## 0，摘要【问题\+解决】\s*\r?\n([\s\S]*?)\r?\n### 英文摘要（AAAI-27 提交版）/,
  "中文摘要",
).split(/\r?\n\s*\r?\n/);
const englishAbstract = requireMatch(
  /### 英文摘要（AAAI-27 提交版）\s*\r?\n([\s\S]*?)(?:\r?\n超短摘要：|\r?\n## 1，引言)/,
  "英文摘要",
).split(/\r?\n\s*\r?\n/);

const englishFont = "Times New Roman";
const chineseFont = "SimSun";
const bodySize = 20; // 10 pt；保证中英文摘要紧凑地排在一页内

const document = new Document({
  creator: "Yong Diao",
  title,
  subject: "Title, author information, and abstract",
  styles: {
    default: {
      document: {
        run: { font: englishFont, size: bodySize, color: "000000" },
        paragraph: { spacing: { after: 0 } },
      },
    },
  },
  sections: [
    {
      properties: {
        page: {
          size: { width: 11906, height: 16838 },
          margin: { top: 850, right: 1440, bottom: 850, left: 1440 },
        },
      },
      children: [
        new Paragraph({
          alignment: AlignmentType.CENTER,
          spacing: { after: 160, line: 390 },
          children: [
            new TextRun({
              text: titleLine1,
              bold: true,
              font: englishFont,
              size: 32,
              language: { value: "en-US" },
            }),
            ...(titleLine1 === title
              ? []
              : [
                  new TextRun({
                    text: titleLine2,
                    break: 1,
                    bold: true,
                    font: englishFont,
                    size: 32,
                    language: { value: "en-US" },
                  }),
                ]),
          ],
        }),
        new Paragraph({
          alignment: AlignmentType.CENTER,
          spacing: { after: 40 },
          children: [
            new TextRun({
              text: "Yong Diao",
              font: englishFont,
              size: 24,
              language: { value: "en-US" },
            }),
          ],
        }),
        new Paragraph({
          alignment: AlignmentType.CENTER,
          spacing: { after: 20 },
          children: [
            new TextRun({
              text: "Hebei Normal University, Shijiazhuang 050024, China",
              italics: true,
              font: englishFont,
              size: bodySize,
              language: { value: "en-US" },
            }),
          ],
        }),
        new Paragraph({
          alignment: AlignmentType.CENTER,
          spacing: { after: 160 },
          children: [
            new TextRun({
              text: "Email: dyong@stu.hebnu.edu.cn; diaoyong37@gmail.com",
              font: englishFont,
              size: bodySize,
              language: { value: "en-US" },
            }),
          ],
        }),
        new Paragraph({
          spacing: { before: 30, after: 70 },
          children: [
            new TextRun({
              text: "中文摘要",
              bold: true,
              font: chineseFont,
              size: 24,
              language: { value: "zh-CN" },
            }),
          ],
        }),
        ...chineseAbstract.map(
          (text) =>
            new Paragraph({
              alignment: AlignmentType.JUSTIFIED,
              indent: { firstLine: 420 },
              spacing: { line: 300, after: 70 },
              children: [
                new TextRun({
                  text,
                  font: chineseFont,
                  size: bodySize,
                  language: { value: "zh-CN" },
                }),
              ],
            }),
        ),
        new Paragraph({
          spacing: { before: 70, after: 70 },
          children: [
            new TextRun({
              text: "Abstract",
              bold: true,
              font: englishFont,
              size: 24,
              language: { value: "en-US" },
            }),
          ],
        }),
        ...englishAbstract.map(
          (text) =>
            new Paragraph({
              alignment: AlignmentType.JUSTIFIED,
              spacing: { line: 280, after: 60 },
              children: [
                new TextRun({
                  text,
                  font: englishFont,
                  size: bodySize,
                  language: { value: "en-US" },
                }),
              ],
            }),
        ),
      ],
    },
  ],
});

Packer.toBuffer(document).then((buffer) => {
  fs.writeFileSync(outputPath, buffer);
  process.stdout.write(`${outputPath}\n`);
});
