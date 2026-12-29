"""核對 G2 的本機課表、兩張表、逐課摘要與重播連結。無需網路或第三方套件。"""
from collections import Counter
import json
from pathlib import Path
import re

HERE = Path(__file__).resolve().parent
STAMP = r"(?:\d+:)?\d{2}:\d{2}"
RANGES = re.compile(rf"(?<![\d:])({STAMP})–({STAMP})(?![\d:])")
JUMP = re.compile(r"\[([^]]+)\]\(https://www.youtube.com/watch\?v=([\w-]{11})&t=(\d+)s\)")
GAPS = {
    "12": ["46:24–46:45"],
    "30": ["31:02–31:38", "34:52–36:20", "40:15–40:43", "42:24–42:39",
           "46:33–47:06", "47:31–49:04"],
}
FULL = "全片文字或語音"


def check(ok, message):
    if not ok:
        raise ValueError(message)


def seconds(stamp):
    check(re.fullmatch(STAMP, stamp), stamp)
    h, m, s = (int(v) for v in ("0:" + stamp if stamp.count(":") == 1 else stamp).split(":"))
    check(m < 60 and s < 60, stamp)
    return h * 3600 + m * 60 + s


def rows(doc):
    data = [[v.strip() for v in row.split("|")[1:-1]]
            for row in doc.splitlines() if re.match(r"^\| \d\d \|", row)]
    check([row[0] for row in data] == [f"{i:02}" for i in range(1, 34)], "序號或順序不符")
    return data


def audit(root=HERE):
    def read(name):
        return (root / name).read_text(encoding="utf-8")

    html = read("本機課表.html")
    lessons = json.loads(re.search(r"const lessons = (\[.*?\]);", html, re.S)[1])
    master, index = read("00-影片總表.md"), read("README.md")
    check(len({row["id"] for row in lessons}) == 33, "影片 ID 重複或不足")
    cases, lengths, files = Counter(), Counter(), set()
    ranges, affected, by_id = 0, 0, {}
    timed_rules, unreported, stamps = 0, 0, 0
    for lesson, a, b in zip(lessons, rows(master), rows(index), strict=True):
        no, vid, duration, status, span, gap, link, pending = a
        url = "https://www.youtube.com/watch?v=" + lesson["id"]
        title, file = re.fullmatch(r"\[(.+?)\]\(([^/]+\.md)\)", link).groups()
        # 第 33 支使用長片名中的簡稱。
        check(title == lesson["title"] or (no == "33" and title == "合約網格完整攻略"
              and title in lesson["title"]), f"{no} 題名")
        check((lesson["no"], vid) == (no, f"`{lesson['id']}`"), f"{no} 影片")
        check(file not in files and file.startswith(no + "-" if no != "33" else "補充-"), file)
        files.add(file)
        check(b[2:7] == [link, f"[YouTube]({url})", duration, span, status], f"{no} 索引")
        check(span == "00:00–" + duration and pending, f"{no} 範圍或疑點")
        check(status == ("部分" if no in GAPS else FULL), f"{no} 分類")
        doc = read(file)
        header = (f"# {no}｜{title}\n\n- [YouTube 原片]({url}) · 片長 {duration} · "
                  f"查核狀態 **{status}**\n- 實際查看範圍 {span}")
        check(doc.startswith(header), f"{no} 摘要表頭")
        for heading in ("## 操作示範與畫面", "## 講者明說的規則", "## 查核者推論及待核問題"):
            check(heading in doc, f"{no} 缺 {heading}")
        gaps = [m[0] for m in RANGES.finditer(gap)]
        check(gaps == GAPS.get(no, []), f"{no} 缺段表")
        if not gaps:
            check(gap == "未發現語音缺段" and "無已知缺段" in doc.splitlines()[3], f"{no} 缺段說明")
        for interval in gaps:
            start, end = interval.split("–")
            check(interval in doc and f"[{interval}]({url}&t={seconds(start)}s)" in master,
                  f"{no} 缺段定位 {interval}")
            affected += seconds(end) - seconds(start)
        limit = seconds(duration)
        for start, end in RANGES.findall(doc):
            check(seconds(start) < seconds(end) <= limit, f"{no} {start}–{end}")
            ranges += 1
        # 16 的 58:38 特指播放器初載長度，原摘要另寫明實際結束在 58:37。
        body = doc.replace("初載顯示 58:38", "初載顯示") if no == "16" else doc
        for stamp in re.findall(rf"(?<![\d:])({STAMP})(?![\d:])", body):
            check(seconds(stamp) <= limit, f"{no} 單點 {stamp}")
            stamps += 1
        section = doc.split("## 講者明說的規則", 1)[1].split("\n## ", 1)[0].splitlines()
        for i, line in enumerate(section):
            if not line.startswith("|") or "---" in line or (
                    i + 1 < len(section) and "---" in section[i + 1]):
                continue
            if re.search(STAMP, line):
                timed_rules += 1
            else:
                check(no == "12" and "全片可辨識段" in line and "未提及具體停損" in line,
                      f"{no} 規則表缺定位 {line}")
                unreported += 1
        by_id[lesson["id"]] = (no, limit)
        cases[status] += 1
        lengths[status] += limit
    check(sum(lengths.values()) == 124453 and affected == 314, "片長或待核區間總秒數")
    counts = {}
    for filename in ("00-影片總表.md", "研究對照與更新建議.md", "逐課研究索引.md"):
        contents = read(filename)
        jumps = JUMP.findall(contents)
        check(len(jumps) == contents.count("&t=") > 0, f"{filename} 重播連結格式")
        seen = []
        for label, vid, t in jumps:
            no, limit = by_id[vid]
            seen.append(no)
            stamp = re.search(STAMP, label)
            number = re.match(r"(?:第 )?(\d+) *(?:｜|堂)", label)
            check(stamp and seconds(stamp[0]) == int(t) < limit, f"{filename} {label} 秒數")
            check(not number or int(number[1]) == int(no), f"{filename} {label} 編號")
            for start, end in RANGES.findall(label):
                check(seconds(start) < seconds(end) <= limit, f"{filename} {label} 範圍")
        if filename == "逐課研究索引.md":
            check(seen == [l["no"] for l in lessons], "每支應有一個依序對應的定位連結")
        counts[filename] = len(jumps)
    return {"summaries": len(files), "classes": dict(cases), "seconds": dict(lengths),
            "time_references": stamps, "timed_rule_rows": timed_rules,
            "unreported_rule_rows": unreported, "range_pairs": ranges,
            "jump_links": counts, "affected_window_seconds": affected}


if __name__ == "__main__":
    print(json.dumps(audit(), ensure_ascii=False, indent=2))
