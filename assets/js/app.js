function escapeHtml(s) {
  return String(s).replace(
    /[&<>"]/g,
    (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[c],
  );
}

// ![alt](src "caption") — src is an http(s) URL or a path from the site root, e.g. assets/img/posts/x.png.
// The path pattern has no ":" so javascript:/data: URLs can't get in.
const IMG_SRC = String.raw`(https?:\/\/[^\s)]+|[\w./%-]+)`;
const IMG_INLINE = new RegExp(
  String.raw`!\[([^\]]*)\]\(` + IMG_SRC + String.raw`(?:\s+&quot;(.*?)&quot;)?\)`,
  "g",
);
const IMG_BLOCK = new RegExp(
  String.raw`^!\[[^\]]*\]\(` + IMG_SRC + String.raw`(?:\s+"([^"]*)")?\)\s*$`,
);

function inlineMd(s) {
  return escapeHtml(s)
    .replace(IMG_INLINE, '<img src="$2" alt="$1" title="$3" loading="lazy">')
    .replace(/\*\*(.+?)\*\*/g, "<strong>$1</strong>")
    .replace(/\*(.+?)\*/g, "<em>$1</em>")
    // _italic_ only at word boundaries, so snake_case names stay intact
    .replace(/(^|[\s(])_([^_\s][^_]*?)_(?=$|[\s).,:;!?])/g, "$1<em>$2</em>")
    .replace(/`(.+?)`/g, "<code>$1</code>")
    .replace(
      /\[(.+?)\]\((https?:\/\/[^ )]+)\)/g,
      '<a href="$2" target="_blank" rel="noreferrer">$1</a>',
    )
    .replace(/\[(.+?)\]\((#post-[\w-]+)\)/g, '<a href="$2">$1</a>'); // link to another post by slug
}

function renderMath(tex, displayMode) {
  // Posts were run through a formatter that escaped _ and * inside math
  tex = tex.replace(/\\([_*])/g, "$1").trim();
  if (!window.katex) return escapeHtml(tex);
  return katex.renderToString(tex, { displayMode, throwOnError: false });
}

const tableCells = (line) =>
  line
    .trim()
    .replace(/^\||\|$/g, "")
    .split("|")
    .map((c) => inlineMd(c.trim()));

// Paragraph text and (nested) lists mixed in one block, line by line
function renderFlow(lines) {
  let html = "",
    para = [],
    quote = [];
  const stack = []; // open lists: { tag, indent }
  const flushP = () => {
    if (para.length) html += "<p>" + para.map(inlineMd).join("<br>") + "</p>";
    para = [];
    if (quote.length)
      html += "<blockquote><p>" + quote.map(inlineMd).join("<br>") + "</p></blockquote>";
    quote = [];
  };
  const closeTo = (indent) => {
    // stack[stack.length - 1] instead of .at(-1): Safari before 15.4 has no .at()
    while (stack.length && stack[stack.length - 1].indent > indent)
      html += "</li></" + stack.pop().tag + ">";
  };
  for (const line of lines) {
    const m = line.match(/^(\s*)([-*+]|\d+[.)])\s+(.*)$/);
    const fig = line.match(IMG_BLOCK); // image alone on an unindented line = figure with caption
    const q = line.match(/^\s*>\s?(.*)$/); // > quote; consecutive > lines form one block
    if (q) {
      closeTo(-1);
      if (para.length) flushP();
      quote.push(q[1]);
      continue;
    }
    if (quote.length) flushP();
    if (fig) {
      closeTo(-1);
      flushP();
      html +=
        // click opens the full-size image: diagrams get small on phones
        `<figure><a href="${escapeHtml(fig[1])}" target="_blank" rel="noreferrer">` +
        inlineMd(line.trim()) +
        "</a>" +
        (fig[2] ? "<figcaption>" + inlineMd(fig[2]) + "</figcaption>" : "") +
        "</figure>";
    } else if (/^\s*([-*_])(\s*\1){2,}\s*$/.test(line)) {
      // --- / *** / ___ : short dash that closes a section
      closeTo(-1);
      flushP();
      html += '<hr class="sec-end">';
    } else if (m) {
      flushP();
      const indent = m[1].length,
        tag = /\d/.test(m[2]) ? "ol" : "ul";
      closeTo(indent);
      const top = stack[stack.length - 1];
      if (top && top.indent === indent && top.tag === tag) html += "</li>";
      else {
        if (top && top.indent === indent)
          html += "</li></" + stack.pop().tag + ">"; // switched - to 1. at same level
        const n = parseInt(m[2]);
        html += tag === "ol" && n > 1 ? `<ol start="${n}">` : `<${tag}>`;
        stack.push({ tag, indent });
      }
      html += "<li>" + inlineMd(m[3]);
    } else if (stack.length && /^\s/.test(line))
      html += "<br>" + inlineMd(line.trim()); // indented continuation of an item
    else {
      closeTo(-1);
      para.push(line);
    }
  }
  closeTo(-1);
  flushP();
  return html;
}

function renderMarkdown(md) {
  // Pull code and math out first so blank lines, | and * inside them survive the parser
  const slots = [];
  const keep = (html, block) =>
    (block ? "\n\n" : "") +
    "\u0000" +
    (slots.push(html) - 1) +
    "\u0000" +
    (block ? "\n\n" : "");
  md = String(md)
    .replace(/\r/g, "")
    .replace(/^[ \t]*```[^\n]*\n([\s\S]*?)\n[ \t]*```[ \t]*$/gm, (_, code) =>
      keep('<pre class="code"><code>' + escapeHtml(code) + "</code></pre>", true),
    )
    .replace(/^(\s*[^|\s].*)\n(?=\s*\|)/gm, "$1\n\n") // table needs its own block
    .replace(/^(\s*\|.*)\n(?=\s*[^|\s])/gm, "$1\n\n") // and text right after a table is not a row
    .replace(/\$\$((?:(?!\$\$)[\s\S])*?\\\[[\s\S]*?)\$\$/g, "$1") // $$ around \[...\]
    .replace(/\$\\\[/g, "\\[")
    .replace(/\\\]\$/g, "\\]")
    .replace(/\$\$([\s\S]+?)\$\$|\\\[([\s\S]+?)\\\]/g, (_, a, b) =>
      keep(renderMath(a ?? b, true), true),
    )
    // no regex lookbehind here: Safari before 16.4 rejects it and the whole script fails to load
    .replace(/\\\(([\s\S]+?)\\\)|(^|[^\\])\$([^$\n]*[^$\n\\])\$/g, (_, a, pre, b) =>
      (pre || "") + keep(renderMath(a ?? b, false), false),
    )
    .replace(/\\\$/g, "$"); // \$ = literal dollar sign
  return md
    .trim()
    .split(/\n\s*\n/)
    .map((block) => {
      const lines = block.split("\n").filter((x) => x.trim());
      if (/^\u0000\d+\u0000$/.test(block.trim())) return block.trim();
      if (
        lines.length > 1 &&
        /^\s*\|/.test(lines[0]) &&
        /^\s*\|?\s*:?-{3,}/.test(lines[1])
      )
        return (
          '<div class="table-wrap"><table><thead><tr>' +
          tableCells(lines[0])
            .map((c) => "<th>" + c + "</th>")
            .join("") +
          "</tr></thead><tbody>" +
          lines
            .slice(2)
            .map(
              (l) =>
                "<tr>" +
                tableCells(l)
                  .map((c) => "<td>" + c + "</td>")
                  .join("") +
                "</tr>",
            )
            .join("") +
          "</tbody></table></div>"
        );
      if (/^### /.test(block))
        return "<h3>" + inlineMd(block.slice(4)) + "</h3>";
      if (/^## /.test(block))
        return "<h2>" + inlineMd(block.slice(3)) + "</h2>";
      if (/^# /.test(block)) return "<h1>" + inlineMd(block.slice(2)) + "</h1>";
      return renderFlow(lines);
    })
    .join("\n")
    .replace(/\u0000(\d+)\u0000/g, (_, i) => slots[i]);
}

// Frontmatter is `key: <JSON value>`. A value may span several lines and keep the
// trailing commas Prettier adds (`"en": "...",\n}`), so join lines per key and drop those commas.
// shortcut: not a full YAML parser; comments, plain unquoted strings and block lists are not supported
function parseFrontmatter(text) {
  const meta = {};
  let key = null;
  for (const line of text.split(/\r?\n/)) {
    const m = line.match(/^([A-Za-z_][\w-]*):(.*)$/);
    if (m) meta[(key = m[1])] = m[2];
    else if (key) meta[key] += "\n" + line;
  }
  for (const k in meta)
    meta[k] = JSON.parse(meta[k].replace(/,(\s*[}\]])/g, "$1").trim());
  return meta;
}

async function loadPosts() {
  try {
    const response = await fetch("content/posts/index.json");

    if (!response.ok) {
      throw new Error("Cannot load post index");
    }

    const list = await response.json();

    const loaded = await Promise.all(
      list.map(async (item) => {
       try {
        const response = await fetch(item.file);

        if (!response.ok) {
          throw new Error(`Cannot load ${item.file}`);
        }

        const raw = (await response.text()).replace(/^﻿/, "");

        const match = raw.match(
          /^---[ \t]*\r?\n([\s\S]*?)\r?\n---[ \t]*(?:\r?\n|$)/,
        );

        let meta = {};
        let content = raw;

        if (match) {
          meta = parseFrontmatter(match[1]);
          content = raw.slice(match[0].length);
        }
        if (!meta.title || !meta.date) throw new Error("missing title or date");

        const body = content.trim().split("<!-- EN -->");

        return {
          ...item,
          ...meta,
          body: {
            vi: (body[0] || "").trim(),
            en: (body[1] || body[0] || "").trim(),
          },
        };
       } catch (error) {
        // one broken post must not hide all the others
        console.error(`Skipped ${item.file}:`, error.message);
        return null;
       }
      }),
    );
    // newest first by the dd/mm/yyyy date; same-day posts: later in index.json comes first
    const day = (p) => String(p.date.vi).split("/").reverse().join("");
    posts = loaded
      .filter(Boolean)
      .reverse()
      .sort((a, b) => day(b).localeCompare(day(a)));
  } catch (error) {
    console.error("Markdown loading failed:", error);
    posts = [];
  }
}

const T = {
  vi: {
    nav1: "Hồ sơ",
    nav2: "Blog",
    role: "Sinh viên Khoa học dữ liệu",
    h1: "Mình viết code để hiểu mọi thứ vận hành thế nào.",
    lead: "Mình là Tien Nguyen. Mình thích thuật toán, giao diện dễ dùng và những công cụ nhỏ giải quyết đúng một vấn đề.",
    c1: "Liên hệ",
    c2: "Xem dự án",
    c3: "Tải CV",
    f1: "Trường",
    f1v: "Đại học Sài Gòn",
    f2: "Niên khóa",
    trH: "Bài viết thịnh hành",
    trP: "Những bài được đọc nhiều nhất.",
    all2: "Xem tất cả bài viết",
    back: "← Tất cả bài viết",
    more: "Bài viết khác",
    projH: "Dự án",
    projP: "Một vài thứ mình đã xây dựng.",
    src: "Xem mã nguồn",
    moreProj: "Xem thêm dự án trên GitHub ↗",
    ct: "Có ý tưởng? Cùng trò chuyện nhé.",
    cp: "Mình sẵn sàng trao đổi về nghiên cứu, thực tập và dự án.",
    copy: "Sao chép email",
    copied: "Đã sao chép email",
    bh: "Ghi chép từ quá trình học",
    bp: "Ghi chú, cách mình làm dự án và những điều mình còn đang tìm hiểu.",
    ph: "Tìm bài viết",
    all: "Tất cả",
    found: "Nền tảng",
    ml: "Học máy",
    dl: "Học sâu",
    llm: "NLP & LLM",
    mlops: "MLOps & giám sát",
    pager: "Phân trang",
    toc: "Mục lục",
    empty: "Không có bài nào khớp. Thử xóa từ khóa hoặc đổi chủ đề.",
    read: "Gửi phản hồi về bài này",
    foot: "Được tạo nên từ sự tò mò.",
    notesLink: "Đọc ghi chép",
    P: [
      [
        "Học máy · Y tế",
        "Sepsis ICU Mortality",
        "Kiểm định theo thời gian 12 năm trên MIMIC-IV (12.528 bệnh nhân sepsis-3 trong ICU). Logistic Regression và LightGBM được huấn luyện trên 2008–10, đóng băng rồi đo AUROC, calibration và tỷ số O:E qua từng giai đoạn ba năm, kèm kiểm định tương đương ±0,03. Nguồn drift được tìm bằng domain classifier, PSI và local refit gain. Một quy tắc cập nhật chốt ngưỡng trước bằng mô phỏng đã chọn đúng việc huấn luyện lại khi drift lớn nhất.",
      ],
      [
        "LLM · Truy xuất thông tin",
        "RAG Evaluation Lab",
        "Hệ thống hỏi đáp trên tài liệu, kết hợp BM25 với dense retrieval và có bước reranking. Chất lượng truy xuất được đo bằng Precision@K, Recall@K, MRR và NDCG. Câu trả lời được kiểm tra xem có bám vào tài liệu tìm được hay không.",
      ],
      [
        "LLM · Tự động hóa",
        "Invoice Extractor",
        "Dùng LLM trích xuất hóa đơn tiếng Việt thành JSON theo schema. Kết quả được kiểm tra lại sau khi sinh: đúng kiểu dữ liệu, số tiền là số nguyên VND, số lượng × đơn giá khớp với tổng tiền. Thiếu thông tin thì trả về null thay vì đoán.",
      ],
    ],
  },
  en: {
    nav1: "Profile",
    nav2: "Blog",
    role: "Data science student",
    h1: "I write code to understand how things work.",
    lead: "I'm Tien Nguyen. I like algorithms, interfaces that are easy to use, and small tools that solve exactly one problem.",
    c1: "Get in touch",
    c2: "See projects",
    c3: "Download CV",
    f1: "School",
    f1v: "Sai Gon University",
    f2: "Years",
    trH: "Trending posts",
    trP: "The most-read posts.",
    all2: "See all posts",
    back: "← All posts",
    more: "More posts",
    projH: "Projects",
    projP: "A few things I have built.",
    src: "View source",
    moreProj: "More projects on GitHub ↗",
    ct: "Have an idea? Let's talk.",
    cp: "Open to research collaborations, internships and projects.",
    copy: "Copy email",
    copied: "Email copied",
    bh: "Notes from the learning process",
    bp: "CS notes, how I build projects, and things I'm still figuring out.",
    ph: "Search posts",
    all: "All",
    found: "Foundations",
    ml: "Machine learning",
    dl: "Deep learning",
    llm: "NLP & LLMs",
    mlops: "MLOps & monitoring",
    pager: "Pages",
    toc: "Contents",
    empty: "No posts match. Clear the search or pick another topic.",
    read: "Send feedback on this post",
    foot: "Made with curiosity.",
    notesLink: "Read the notes",
    P: [
      [
        "Machine learning · Healthcare",
        "Sepsis ICU Mortality",
        "A 12-year temporal validation on MIMIC-IV (12,528 ICU sepsis-3 patients). Logistic regression and LightGBM were trained on 2008–10, frozen, and tracked for AUROC, calibration and O:E ratio across three-year windows, with a ±0.03 equivalence test. Drift sources were traced with a domain classifier, PSI and local refit gain. An updating rule with thresholds fixed in advance by simulation chose refitting exactly when drift was largest.",
      ],
      [
        "LLM · Information retrieval",
        "RAG Evaluation Lab",
        "A document question-answering system that combines BM25 with dense retrieval and adds a reranking step. Retrieval quality is measured with Precision@K, Recall@K, MRR and NDCG, and answers are checked against the retrieved documents.",
      ],
      [
        "LLM · Automation",
        "Invoice Extractor",
        "Uses an LLM to turn Vietnamese invoices into JSON that follows a schema. The output is validated afterwards: correct types, amounts as whole VND, and quantity × unit price matching the total. Missing fields come back as null instead of guesses.",
      ],
    ],
  },
};
const TAGS = [
  ["Python", "LightGBM", "MIMIC-IV", "Calibration", "Optuna"],
  ["Python", "RAG", "BM25", "Vector search"],
  ["Python", "LLM", "JSON Schema", "Prompt"],
];
// shortcut: every repo points at github.com until real repo URLs are filled in
const REPO = ["https://github.com/", "https://github.com/TienNguyen0712/uit-viquad-rag-evaluation", "https://github.com/"];
const PROJ_POST = ["mo-hinh-suy-giam", "danh-gia-llm", "ai-agents"]; // blog post behind each project
const COV = [
  // ICU: vital-sign trace, then a dashed declining performance line
  '<svg viewBox="0 0 200 110"><path class="l" d="M20 92h160M20 92V18"/><path class="a" d="M26 58h26l8-22 10 40 8-28 6 10h18"/><path class="l" d="M112 34l22 10 22 8 20 18" stroke-dasharray="4 5"/><circle class="y" cx="176" cy="70" r="6"/></svg>',
  // RAG: stacked documents and a search lens
  '<svg viewBox="0 0 200 110"><rect class="k" x="36" y="24" width="52" height="66" rx="4"/><rect x="46" y="16" width="52" height="66" rx="4" style="fill:var(--bg);stroke:var(--ink);stroke-width:2"/><path class="l" d="M56 34h32M56 46h32M56 58h22"/><circle class="a" cx="134" cy="50" r="22"/><path class="a" d="M150 66l18 18"/><circle class="y" cx="134" cy="50" r="7"/></svg>',
  // Invoice: receipt -> arrow -> { JSON }
  '<svg viewBox="0 0 200 110"><path class="l" d="M36 14h50v80l-8-6-8 6-9-6-8 6-9-6-8 6z"/><path class="l" d="M46 32h30M46 44h30M46 56h18"/><path class="a" d="M100 54h28m-8-8 8 8-8 8"/><path class="l" d="M152 26c-8 0-8 4-8 12s-4 12-8 12c4 0 8 4 8 12s0 12 8 12M170 26c8 0 8 4 8 12s4 12 8 12c-4 0-8 4-8 12s0 12-8 12"/><circle class="y" cx="161" cy="50" r="5"/></svg>',
];
const EMAIL = "dangtien07122005@gmail.com"; // replace with your real email
let lang = "vi",
  filt = "all",
  q = "",
  page = 1;
const PER_PAGE = 9; // 3 rows of the 3-column card grid
const $ = (s) => document.querySelector(s),
  t = (k) => T[lang][k];
function toast(m) {
  const e = $("#toast");
  e.textContent = m;
  e.classList.add("show");
  clearTimeout(toast.h);
  toast.h = setTimeout(() => e.classList.remove("show"), 1800);
}
function renderProj() {
  $("#plist").innerHTML = t("P")
    .map(
      (p, i) =>
        `<article class="pr rv${i % 2 ? " flip" : ""}"><div class="pcov">${COV[i]}</div><div class="pi"><small>${p[0]}</small><h3>${p[1]}</h3><p>${p[2]}</p>${tg(TAGS[i])}<span class="plinks"><a class="lnk" href="${REPO[i]}" target="_blank" rel="noreferrer">${t("src")} <span aria-hidden="true">↗</span></a><a class="lnk" href="#post-${PROJ_POST[i]}">${t("notesLink")} <span aria-hidden="true">→</span></a></span></div></article>`,
    )
    .join("");
  watch();
}
const postData = () =>
  posts.map((p) => [
    p.category,
    p.date[lang] || p.date.vi,
    p.title[lang] || p.title.vi,
    p.description[lang] || p.description.vi,
    p.tags[lang] || p.tags.vi,
    p.body[lang] || p.body.vi,
  ]);
// Reading time counts only the prose people read (~230 words/min): code, LaTeX source,
// image lines and table/markdown syntax are left out. Views still drive the trending order.
const views = (i) => {
  const words = (posts[i]?.body[lang] || "")
    .replace(/```[\s\S]*?```/g, " ") // code blocks
    .replace(/\$\$[\s\S]*?\$\$|\\\[[\s\S]*?\\\]/g, " ") // display math
    .replace(/\\\(.*?\\\)/g, " x ") // inline math reads as about one word
    .replace(/^!\[.*$/gm, " ") // figures
    .replace(/^\s*\|?[\s:|-]+\|?\s*$/gm, " ") // table separator rows
    .replace(/[|#*>`_-]+/g, " ") // markdown symbols
    .split(/\s+/)
    .filter(Boolean).length;
  const min = Math.max(1, Math.round(words / 230));
  return min + (lang === "vi" ? " phút đọc" : " min read");
};
const tg = (a) =>
  `<span class="tags">${a.map((x) => `<span>${x}</span>`).join("")}</span>`;
const card = (i) => {
  const b = postData()[i];
  if (!b) return "";
  return `<a class="card" href="#post-${posts[i].slug}"><span class="m"><span>${b[1]}</span><span>${views(i)}</span></span><h3>${b[2]}</h3><p>${b[3]}</p>${tg(b[4])}</a>`;
};
function renderTrend() {
  $("#trend").innerHTML = posts
    .map((p, i) => i)
    .sort((a, b) => (posts[b].views || 0) - (posts[a].views || 0))
    .slice(0, 3)
    .map(card)
    .join("");
}

function renderBlog() {
  const c = ["all", "found", "ml", "dl", "llm", "mlops"];
  $("#chips").innerHTML = c
    .map(
      (k) =>
        `<button class="chip" aria-pressed="${k === filt}" data-f="${k}">${t(k)}</button>`,
    )
    .join(" ");
  const data = postData();
  const L = data
    .map((b, i) => [b, i])
    .filter(
      ([b]) =>
        (filt === "all" || b[0] === filt) &&
        (b[2] + b[3] + b[4].join(" ")).toLowerCase().includes(q.toLowerCase()),
    );
  $("#cnt").textContent =
    lang === "vi"
      ? L.length + " bài viết"
      : L.length + (L.length === 1 ? " post" : " posts");
  const pages = Math.max(1, Math.ceil(L.length / PER_PAGE));
  page = Math.min(page, pages);
  $("#plist2").innerHTML =
    L.slice((page - 1) * PER_PAGE, page * PER_PAGE)
      .map(([, i]) => card(i))
      .join("") ||
    `<div class="empty" style="grid-column:1/-1">${t("empty")}</div>`;
  const pg = $("#pager");
  pg.setAttribute("aria-label", t("pager"));
  pg.innerHTML =
    pages > 1
      ? Array.from(
          { length: pages },
          (_, k) =>
            `<button class="chip" data-p="${k + 1}"${k + 1 === page ? ' aria-current="page"' : ""}>${k + 1}</button>`,
        ).join("")
      : "";
}

function renderArticle() {
  const b = postData()[cur];
  if (!b) return;
  $("#article").innerHTML =
    `<div class="art"><a class="back" href="#blog">${t("back")}</a><h1>${b[2]}</h1><p class="am">${b[1]} · ${views(cur)}</p>${tg(b[4])}<div class="markdown-body">${renderMarkdown(b[5] || "")}</div><a class="btn" href="mailto:${EMAIL}?subject=${encodeURIComponent(b[2])}">${t("read")}</a></div><section class="more"><h2>${t("more")}</h2><div class="cards">${posts.length > 1 ? card((cur + 1) % posts.length) : ""}${posts.length > 2 ? card((cur + 2) % posts.length) : ""}</div></section>`;
  // table of contents from the rendered headings; long posts list only the ## sections
  const body = $("#article .markdown-body"),
    hs = [...body.querySelectorAll("h2, h3")],
    deep = hs.length <= 25;
  if (hs.length < 3) return;
  const items = hs
    .map((h, i) => ((h.id = "s" + i), h))
    .filter((h) => deep || h.tagName === "H2")
    .map(
      (h) =>
        `<li class="${h.tagName.toLowerCase()}"><a href="#post-${posts[cur].slug}" data-toc="${h.id}">${escapeHtml(h.textContent)}</a></li>`,
    )
    .join("");
  body.insertAdjacentHTML(
    "beforebegin",
    `<details class="toc" open><summary>${t("toc")}</summary><ul>${items}</ul></details>`,
  );
}
function route() {
  const h = location.hash,
    m = h.match(/^#post-([\w-]+)$/),
    // slug links stay valid when index.json order changes; old numeric links still work
    idx = m ? (/^\d+$/.test(m[1]) ? +m[1] : posts.findIndex((p) => p.slug === m[1])) : -1;
  let k = m ? "article" : h === "#blog" ? "blog" : "profile";
  if (m && !posts[idx]) k = "blog";
  ["profile", "blog", "article"].forEach((x) =>
    $("#" + x).classList.toggle("hidden", x !== k),
  );
  document.querySelectorAll(".tab").forEach((x) => {
    const on = x.dataset.page === (k === "article" ? "blog" : k);
    on
      ? x.setAttribute("aria-current", "page")
      : x.removeAttribute("aria-current");
  });
  if (k === "article") {
    cur = idx;
    renderArticle();
  }
  if (k !== lastK || k === "article") scrollTo(0, 0);
  lastK = k;
}
const nav = (k) => {
  const h = "#" + k;
  location.hash === h ? route() : (location.hash = h);
};
addEventListener("hashchange", route);
function setLang() {
  document.documentElement.lang = lang;
  document
    .querySelectorAll("[data-i]")
    .forEach((e) => (e.textContent = t(e.dataset.i)));
  document
    .querySelectorAll("[data-ph]")
    .forEach((e) => (e.placeholder = t(e.dataset.ph)));
  $("#lang").textContent = lang === "vi" ? "EN" : "VI";
  renderProj();
  renderBlog();
  renderTrend();
  renderArticle();
}
let posts = [];
let cur = -1,
  lastK = "";
// Interactions
document.addEventListener("click", (e) => {
  const f = e.target.closest("[data-f]");
  if (f) {
    filt = f.dataset.f;
    page = 1;
    renderBlog();
  }
  const p = e.target.closest("[data-p]");
  if (p) {
    page = +p.dataset.p;
    renderBlog();
    $("#blog").scrollIntoView({ block: "start" });
  }
  const tc = e.target.closest("[data-toc]");
  if (tc) {
    // jump inside the post without touching the #post-slug route
    e.preventDefault();
    document.getElementById(tc.dataset.toc).scrollIntoView({
      behavior: matchMedia("(prefers-reduced-motion: reduce)").matches ? "auto" : "smooth",
    });
  }
  const pg = e.target.closest("[data-page],[data-go]");
  if (pg) {
    e.preventDefault();
    nav(pg.dataset.page || pg.dataset.go);
  }
});
$("#q").oninput = (e) => {
  q = e.target.value;
  page = 1;
  renderBlog();
};
$("#lang").onclick = () => {
  lang = lang === "vi" ? "en" : "vi";
  setLang();
};
$("#copy").onclick = async () => {
  try {
    await navigator.clipboard.writeText(EMAIL);
  } catch (e) {}
  toast(t("copied"));
};
const mq = matchMedia("(prefers-color-scheme:dark)");
let saved = null;
try {
  saved = localStorage.getItem("theme");
} catch (e) {}
function applyTheme(d) {
  document.documentElement.dataset.theme = d ? "dark" : "light";
  $("#theme").setAttribute("aria-checked", d);
}
applyTheme(saved ? saved === "dark" : mq.matches);
mq.addEventListener("change", (e) => {
  if (!saved) applyTheme(e.matches);
});
$("#theme").onclick = () => {
  const d = document.documentElement.dataset.theme !== "dark";
  applyTheme(d);
  saved = d ? "dark" : "light";
  try {
    localStorage.setItem("theme", saved);
  } catch (e) {}
};
// Effects
const io =
  "IntersectionObserver" in window
    ? new IntersectionObserver(
        (es) =>
          es.forEach((e) => {
            if (e.isIntersecting) {
              e.target.classList.add("in");
              io.unobserve(e.target);
            }
          }),
        { threshold: 0.12 },
      )
    : null;
function watch() {
  document
    .querySelectorAll(".rv:not(.in)")
    .forEach((el) => (io ? io.observe(el) : el.classList.add("in")));
}
{
  let i = 0;
  $("#name").innerHTML = ["Tien", "Nguyen"]
    .map(
      (w) =>
        `<span class="w">${[...w].map((c) => `<span class="ch" style="--i:${i++}" aria-hidden="true">${c}</span>`).join("")}</span>`,
    )
    .join("");
}
$("#mt").innerHTML = ["Python", "Pandas", "Algorithms", "Data viz", "Open data"]
  .map((x) => `<span>${x}</span>`)
  .join("")
  .repeat(2);
const vz = $(".viz");
if (
  matchMedia("(hover:hover) and (prefers-reduced-motion:no-preference)").matches
) {
  vz.addEventListener("mousemove", (e) => {
    const r = vz.getBoundingClientRect();
    vz.style.setProperty(
      "--ry",
      ((e.clientX - r.left) / r.width - 0.5) * 8 + "deg",
    );
    vz.style.setProperty(
      "--rx",
      -((e.clientY - r.top) / r.height - 0.5) * 8 + "deg",
    );
  });
  vz.addEventListener("mouseleave", () => {
    vz.style.setProperty("--rx", "0deg");
    vz.style.setProperty("--ry", "0deg");
  });
}
setLang(); // show page text right away; posts fill in when loaded
loadPosts().then(() => {
  setLang();
  route();
  watch();
});
