"""MS-RCPSP 实例模型与 .def 文件解析。"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Tuple


@dataclass(frozen=True)
class Resource:
    """一个工人（= 一种可重复使用的资源），携带技能-等级表与薪资。"""

    rid: int
    salary: float
    skills: Dict[str, int]

    def can_do(self, skill: str, level: int) -> bool:
        """是否具备完成某任务所需技能等级。"""
        return self.skills.get(skill, -1) >= level


@dataclass(frozen=True)
class Task:
    """一个活动：需要某技能达到某等级，持续 duration 个时间单位。"""

    tid: int
    duration: int
    skill: str
    level: int
    predecessors: Tuple[int, ...]


@dataclass
class Instance:
    """一个完整的 MS-RCPSP 算例。"""

    name: str
    n_tasks: int
    n_resources: int
    n_skills: int
    n_precedence: int
    resources: Dict[int, Resource] = field(default_factory=dict)
    tasks: Dict[int, Task] = field(default_factory=dict)
    successors: Dict[int, Tuple[int, ...]] = field(default_factory=dict)
    # 任务 -> 可胜任资源列表（升序），解码/插入时高频访问，预先算好
    eligible_map: Dict[int, Tuple[int, ...]] = field(default_factory=dict)

    def build_successors(self) -> None:
        """由前驱关系反推后继关系，供插入位置计算使用。"""
        succ: Dict[int, List[int]] = {tid: [] for tid in self.tasks}
        for t in self.tasks.values():
            for p in t.predecessors:
                succ[p].append(t.tid)
        self.successors = {k: tuple(sorted(v)) for k, v in succ.items()}

    def build_eligible(self) -> None:
        """预先计算每个任务的可胜任资源列表（升序）。"""
        self.eligible_map = {
            tid: tuple(self.eligible(tid)) for tid in self.tasks
        }

    def eligible(self, tid: int) -> List[int]:
        """能完成该任务的全部资源 id（升序）。"""
        t = self.tasks[tid]
        return sorted(r.rid for r in self.resources.values() if r.can_do(t.skill, t.level))


# 技能写法在两种算例族里不同：有的写作 "Q2: 1"（同一单元），
# 有的写作 "Q2:" 后跟一个 "1"（拆成两个单元）。统一用正则提取。
_SKILL_RE = re.compile(r"([A-Za-z]\w*)\s*:\s*(\d+)")
_TASK_ROW_RE = re.compile(r"^(\d+)\s+(\d+)\s+([A-Za-z]\w*)\s*:\s*(\d+)\s*(.*)$")
_RES_ROW_RE = re.compile(r"^(\d+)\s+([0-9.]+)\s+(.*)$")


def _skills_from(text: str) -> Dict[str, int]:
    return {name: int(level) for name, level in _SKILL_RE.findall(text)}


def parse_def(path: str | Path) -> Instance:
    """解析 iMOPSE 的 .def 算例文件。"""
    path = Path(path)
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()

    meta = {"tasks": 0, "resources": 0, "precedence": 0, "skills": 0}
    resources: Dict[int, Resource] = {}
    tasks: Dict[int, Task] = {}

    section = None
    for raw in lines:
        line = raw.strip()
        if not line:
            continue

        # 元信息
        if line.startswith("Tasks:"):
            meta["tasks"] = int(line.split(":")[1])
            continue
        if line.startswith("Resources:"):
            meta["resources"] = int(line.split(":")[1])
            continue
        if line.startswith("Precedence relations:"):
            meta["precedence"] = int(line.split(":")[1])
            continue
        if line.startswith("Number of skill types:"):
            meta["skills"] = int(line.split(":")[1])
            continue

        # 分节标记
        if line.startswith("ResourceID"):
            section = "resources"
            continue
        if line.startswith("TaskID"):
            section = "tasks"
            continue
        if line.startswith("==="):
            continue

        # 数据行：按制表符切分后拼回单空格字符串，兼容两种技能写法
        cells = [c.strip() for c in raw.split("\t")]
        joined = " ".join(c for c in cells if c)
        if not joined:
            continue

        if section == "resources":
            m = _RES_ROW_RE.match(joined)
            if m is None:
                continue
            rid, salary, rest = int(m.group(1)), float(m.group(2)), m.group(3)
            resources[rid] = Resource(rid=rid, salary=salary, skills=_skills_from(rest))

        elif section == "tasks":
            m = _TASK_ROW_RE.match(joined)
            if m is None:
                continue
            tid = int(m.group(1))
            duration = int(m.group(2))
            skill = m.group(3)
            level = int(m.group(4))
            preds = [int(x) for x in m.group(5).split() if x.isdigit()]
            tasks[tid] = Task(
                tid=tid,
                duration=duration,
                skill=skill,
                level=level,
                predecessors=tuple(sorted(preds)),
            )

    inst = Instance(
        name=path.stem,
        n_tasks=meta["tasks"],
        n_resources=meta["resources"],
        n_skills=meta["skills"],
        n_precedence=meta["precedence"],
        resources=resources,
        tasks=tasks,
    )
    inst.build_successors()
    inst.build_eligible()
    return inst


def load_family(root: str | Path) -> Dict[str, List[Instance]]:
    """加载某个目录下的全部算例，按子目录（算例族）分组。"""
    root = Path(root)
    grouped: Dict[str, List[Instance]] = {}
    for f in sorted(root.rglob("*.def")):
        grouped.setdefault(f.parent.name, []).append(parse_def(f))
    return grouped


def tighten_instance(inst: Instance, frac: float) -> Instance:
    """按 frac 比例删掉工人，得到一个"技能更紧"的变体算例。

    删除规则是确定性的：优先删掉技能最多（最"万能"）的工人，且始终保证
    每个任务至少还有一个可胜任工人。用来检验"资源越紧，分配决策越重要"。
    """
    if frac <= 0:
        return inst

    n_drop = int(round(len(inst.resources) * frac))
    keep = set(inst.resources)
    for _ in range(n_drop):
        best = None
        for rid in sorted(keep):
            cand = keep - {rid}
            if not all(any(r in cand for r in inst.eligible_map[t]) for t in inst.tasks):
                continue
            score = len(inst.resources[rid].skills)
            if best is None or score > best[0]:
                best = (score, rid)
        if best is None:  # 再删就没有可行解了
            break
        keep.discard(best[1])

    import copy as _copy

    new = _copy.copy(inst)
    new.name = f"{inst.name}_t{int(round(frac * 100))}"
    new.resources = {rid: inst.resources[rid] for rid in sorted(keep)}
    new.n_resources = len(new.resources)
    new.build_eligible()
    return new
