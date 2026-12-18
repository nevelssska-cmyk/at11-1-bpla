#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Независимая проверка папки «Финал» (только стандартная библиотека Python).

Скрипт не импортирует код симулятора и не доверяет готовым сводкам:
он читает манифест, раскладки и сырые ``protocol.json`` / ``final_attempts.json``,
заново считает расстояния по координатам, проверяет геометрию запретной зоны,
условия LED, бюджет ошибки, состав Ф1–Ф6 и контрольные суммы файлов.

Запуск:
    python Финал/проверка.py
Код возврата 0 — все проверки пройдены, 1 — есть расхождения.
"""
from __future__ import annotations

import hashlib
import json
import math
import sys
from pathlib import Path

# Нормативы задачи (не импортируем из проекта — проверка независимая).
FIELD_W, FIELD_H = 6.0, 4.0
NO_FLY = [(4.60, 1.50), (5.90, 1.20), (5.90, 3.80), (4.60, 3.40)]
FORBIDDEN_EXPANSION = 0.23
TARGET_RADIUS = 0.25
IMPACT_RADIUS = 0.04
MAX_RECON_ERROR = 0.13
RECON_ERROR = 0.07
EXECUTOR_ERROR = 0.06
ALIGNMENT_ERROR = 0.02
LED_MIN_S = 1.95
LIMITS_S = {"recon": 360.0, "cv": 180.0, "exec": 360.0}


# --------------------------------------------------------------------------- #
# Геометрия
# --------------------------------------------------------------------------- #
def _seg_dist(p, a, b):
    px, py = p
    ax, ay = a
    bx, by = b
    dx, dy = bx - ax, by - ay
    if dx == 0 and dy == 0:
        return math.hypot(px - ax, py - ay)
    t = ((px - ax) * dx + (py - ay) * dy) / (dx * dx + dy * dy)
    t = max(0.0, min(1.0, t))
    return math.hypot(px - (ax + dx * t), py - (ay + dy * t))


def point_in_polygon(p, poly):
    x, y = p
    inside = False
    n = len(poly)
    for i in range(n):
        x1, y1 = poly[i]
        x2, y2 = poly[(i + 1) % n]
        if (y1 > y) != (y2 > y):
            xin = (x2 - x1) * (y - y1) / (y2 - y1) + x1
            if x < xin:
                inside = not inside
    return inside


def dist_to_polygon(p, poly):
    if point_in_polygon(p, poly):
        return 0.0
    n = len(poly)
    return min(_seg_dist(p, poly[i], poly[(i + 1) % n]) for i in range(n))


def classify_layout(layout):
    """Независимая классификация участков по геометрии F."""
    free_a, nfz_a, other = [], [], []
    for obj in layout:
        p = (float(obj["x"]), float(obj["y"]))
        if obj["klass"] != "A":
            other.append((obj["id"], obj["klass"]))
        elif dist_to_polygon(p, NO_FLY) <= FORBIDDEN_EXPANSION:
            nfz_a.append(obj["id"])
        else:
            free_a.append(obj["id"])
    return free_a, nfz_a, other


def dist(a, b):
    return math.hypot(float(a["x"]) - float(b["x"]), float(a["y"]) - float(b["y"]))


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


# --------------------------------------------------------------------------- #
# Проверки
# --------------------------------------------------------------------------- #
class Checks:
    def __init__(self):
        self.items = []

    def check(self, group, cond, detail=""):
        self.items.append((group, bool(cond), detail))
        return bool(cond)

    @property
    def failed(self):
        return [it for it in self.items if not it[1]]

    @property
    def ok(self):
        return not self.failed


def _median(values):
    s = sorted(values)
    n = len(s)
    if not n:
        return 0.0
    return s[n // 2] if n % 2 else (s[n // 2 - 1] + s[n // 2]) / 2.0


def _check_attempt(chk, group, attempt, free_ids, layout_by_id):
    rows = attempt.get("rows", [])
    name = attempt.get("attempt", "?")
    g = f"{group} / попытка {name}"
    confirmed = [r for r in rows if r.get("status") == "confirmed"]
    ids = [r["plot_id"] for r in confirmed]
    wrong = sorted(set(ids) - free_ids)
    repeats = len(ids) - len(set(ids))
    chk.check(g, set(ids) == free_ids, f"подтверждены не все свободные A: {sorted(set(ids))} vs {sorted(free_ids)}")
    chk.check(g, wrong == [], f"ошибочные операции: {wrong}")
    chk.check(g, repeats == 0, f"повторы: {repeats}")
    chk.check(g, len(rows) == len(free_ids), f"строк {len(rows)}, ожидалось {len(free_ids)}")
    chk.check(g, int(attempt.get("confirmed", -1)) == len(confirmed), "confirmed не совпадает со строками")
    chk.check(g, int(attempt.get("confirmed_distinct", -1)) == len(set(ids)), "confirmed_distinct")
    chk.check(g, int(attempt.get("detected_allowed", -1)) == len(free_ids), "detected_allowed")
    chk.check(g, int(attempt.get("wrong", -1)) == len(wrong), "поле wrong")
    chk.check(g, int(attempt.get("repeats", -1)) == repeats, "поле repeats")
    chk.check(g, attempt.get("passed") is True, "попытка не passed")
    chk.check(g, attempt.get("safe") is True, "попытка не safe")
    chk.check(g, attempt.get("led_safe") is True, "led_safe")
    chk.check(g, attempt.get("timing_ok") is True, "timing_ok")
    chk.check(g, attempt.get("map_current") is True, "map_current")
    chk.check(g, attempt.get("aborted") is False, "aborted")
    for key, lim in LIMITS_S.items():
        chk.check(g, float(attempt.get(f"{key}_s", 1e9)) <= lim,
                  f"{key}_s={attempt.get(f'{key}_s')} > {lim}")
    total_sum = sum(float(attempt.get(f"{k}_s", 0.0)) for k in ("recon", "cv", "exec"))
    chk.check(g, abs(total_sum - float(attempt.get("total_s", 0.0))) <= 0.05,
              f"total_s={attempt.get('total_s')} vs сумма {total_sum:.3f}")

    rec_totals, rec_margins = [], []
    for row in rows:
        pid = row["plot_id"]
        plot = layout_by_id.get(pid)
        chk.check(g, plot is not None, f"участок {pid} отсутствует в раскладке")
        if plot is not None:
            chk.check(g, abs(float(row["plot_xy"]["x"]) - float(plot["x"])) < 1e-9
                      and abs(float(row["plot_xy"]["y"]) - float(plot["y"])) < 1e-9,
                      f"{pid}: plot_xy не совпадает с раскладкой")
        recon = dist(row["plot_xy"], row["map_xy"])
        exec_e = dist(row["map_xy"], row["actual_xy"])
        total = dist(row["plot_xy"], row["actual_xy"])
        tol = 0.00011
        chk.check(g, abs(recon - float(row["recon_error_m"])) <= tol,
                  f"{pid}: recon {row['recon_error_m']} vs пересчёт {recon:.5f}")
        chk.check(g, abs(exec_e - float(row["exec_error_m"])) <= tol,
                  f"{pid}: exec {row['exec_error_m']} vs пересчёт {exec_e:.5f}")
        chk.check(g, abs(total - float(row["total_error_m"])) <= tol,
                  f"{pid}: total {row['total_error_m']} vs пересчёт {total:.5f}")
        chk.check(g, row.get("status") == "confirmed", f"{pid}: status={row.get('status')}")
        chk.check(g, float(row.get("led_continuous_s", 0.0)) >= LED_MIN_S,
                  f"{pid}: LED {row.get('led_continuous_s')} с < {LED_MIN_S}")
        chk.check(g, row.get("map_error_ok") is True, f"{pid}: map_error_ok")
        chk.check(g, total + IMPACT_RADIUS <= TARGET_RADIUS + 1e-12,
                  f"{pid}: total+0.04 > 0.25")
        margin_obs = TARGET_RADIUS - total - IMPACT_RADIUS
        chk.check(g, margin_obs >= 0.06 - 1e-9,
                  f"{pid}: независимый запас {margin_obs:.4f} < 0.06")
        chk.check(g, float(row.get("spot_margin_m", -1.0)) >= 0.0,
                  f"{pid}: записанный запас отрицательный")
        chk.check(g, float(row["total_error_m"]) <= MAX_RECON_ERROR,
                  f"{pid}: ошибка {row['total_error_m']} > {MAX_RECON_ERROR}")
        rec_totals.append(float(row["total_error_m"]))
        rec_margins.append(float(row.get("spot_margin_m", -1.0)))

    if rec_totals:
        chk.check(g, abs(max(rec_totals) - float(attempt.get("max_total_error_m", -1))) <= 0.00011,
                  f"max_total_error_m {attempt.get('max_total_error_m')} vs {max(rec_totals):.4f}")
        chk.check(g, abs(min(rec_margins) - float(attempt.get("min_spot_margin_m", -1))) <= 0.00011,
                  f"min_spot_margin_m {attempt.get('min_spot_margin_m')} vs {min(rec_margins):.4f}")


def _check_proof(chk, group, proof, run_dir: Path, run_id: str):
    for key, value in (proof or {}).items():
        raw = str(value).replace("\\", "/")
        if run_id and run_id in raw:
            rel = raw.split(run_id + "/", 1)[1]
            path = run_dir / rel
            chk.check(group, path.is_file(), f"нет доказательства {key}: {rel}")


def _check_details(chk, group, results_by_id, expect_all_pass: bool, kind: str):
    def txt(fid):
        res = results_by_id.get(fid, {})
        return " ".join([str(res.get("received", ""))] + [str(x) for x in res.get("details", [])])

    f2 = txt("F2")
    f3 = txt("F3")
    f4 = txt("F4")
    f5 = txt("F5")
    f6 = txt("F6")
    if kind == "final" or kind == "improved":
        chk.check(group, "4/4" in f2 and all(p in f2 for p in ("P07", "P08", "P09", "P10")),
                  f"F2: нет 4/4 или не все P07..P10: {f2[:180]}")
        chk.check(group, "причины записаны" in f2, "F2: нет подтверждения причин")
        chk.check(group, "вне разрешённых A: 0" in f2, "F2: подтверждённые вне A")
    else:  # baseline 8 columns
        chk.check(group, "3/4" in f2 and "P08" not in f2,
                  f"F2 базовой должен быть 3/4 без P08: {f2[:180]}")
        chk.check(group, results_by_id["F2"]["passed"] is False, "F2 базовой должен быть FAIL")
    chk.check(group, "confirmed" in f3 and "подтверждено 0" in f3 and "заблокировано 1" in f3
              and "команд LED 0" in f3, "F3: нет подтверждения блокировки и 0 команд LED")
    for reason in ("wrong_or_missing_coordinate_frame", "units_must_be_m",
                   "map_expired", "unknown_calibration_version"):
        chk.check(group, reason in f4, f"F4: нет причины {reason}")
    chk.check(group, "отказ=True" in f4 and f4.count("отказ=True") >= 4, "F4: не все 4 отказа")
    chk.check(group, "uncertain" in f5.lower() and "подтверждено 0" in f5
              and "uncertain_pending_verification" in f5, "F5: нет UNCERTAIN/без повтора")
    for reason in ("stale_localization", "control_link_lost",
                   "control_link_lost_stale_localization"):
        chk.check(group, reason in f6, f"F6: нет причины {reason}")
    chk.check(group, "режим=land" in f6 and "удержание 2" in f6, "F6: нет land/удержания 2 с")
    chk.check(group, "слепого возврата нет" in f6, "F6: нет фразы про слепой возврат")
    if expect_all_pass:
        for fid in ("F1", "F2", "F3", "F4", "F5", "F6"):
            chk.check(group, results_by_id.get(fid, {}).get("passed") is True,
                      f"{fid} не PASS")


def verify(report_dir: str | Path, verbose: bool = True):
    report_dir = Path(report_dir)
    manifest_path = report_dir / "манифест.json"
    chk = Checks()
    if not chk.check("Манифест", manifest_path.is_file(), f"нет {manifest_path}"):
        return chk
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    # Бюджет
    budget_sum = RECON_ERROR + EXECUTOR_ERROR + ALIGNMENT_ERROR + IMPACT_RADIUS
    chk.check("Бюджет", abs(budget_sum - 0.19) < 1e-9, f"сумма {budget_sum}")
    chk.check("Бюджет", budget_sum <= TARGET_RADIUS, "сумма > 0.25")
    chk.check("Бюджет", abs((TARGET_RADIUS - budget_sum) - 0.06) < 1e-9, "запас != 0.06")
    chk.check("Бюджет", abs((TARGET_RADIUS - EXECUTOR_ERROR - ALIGNMENT_ERROR
                             - IMPACT_RADIUS) - MAX_RECON_ERROR) < 1e-9, "MAX_RECON_ERROR")

    observed_final_max = 0.0
    layouts_checked = set()
    best_by_label = {}

    for key, rec in manifest["runs"].items():
        label = rec["label"]
        run_id = rec["run_id"]
        run_dir = report_dir / "результаты" / label
        layout_path = report_dir / rec["layout_file"]
        protocol_path = run_dir / "protocol.json"
        attempts_path = run_dir / "final_attempts.json"
        group = f"Прогон {key} ({label})"
        chk.check(group, run_dir.is_dir(), f"нет папки {run_dir}")
        chk.check(group, protocol_path.is_file(), "нет protocol.json")
        chk.check(group, attempts_path.is_file(), "нет final_attempts.json")
        chk.check(group, layout_path.is_file(), f"нет раскладки {layout_path}")
        if not (protocol_path.is_file() and attempts_path.is_file() and layout_path.is_file()):
            continue

        for file_name, path, key_hash in (
            ("protocol.json", protocol_path, "protocol_sha256"),
            ("final_attempts.json", attempts_path, "attempts_sha256"),
            (layout_path.name, layout_path, "layout_sha256"),
        ):
            chk.check(group, sha256(path) == rec.get(key_hash),
                      f"sha256 {file_name} не совпадает с манифестом")

        protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
        attempts_doc = json.loads(attempts_path.read_text(encoding="utf-8"))
        layout_doc = json.loads(layout_path.read_text(encoding="utf-8"))
        layout = protocol["layout"]
        layout_by_id = {obj["id"]: obj for obj in layout}
        free_a, nfz_a, other = classify_layout(layout)
        if label not in layouts_checked:
            layouts_checked.add(label)
            gl = f"Раскладка {Path(rec['layout_file']).name}"
            chk.check(gl, len(free_a) == 6, f"свободных A {len(free_a)}, ожидалось 6")
            chk.check(gl, len(nfz_a) == 2, f"A в NFZ {len(nfz_a)}, ожидалось 2")
            chk.check(gl, len([o for o in other if o[1] == "B"]) == 1, "B != 1")
            chk.check(gl, len([o for o in other if o[1] == "U"]) == 1, "U != 1")
            chk.check(gl, len(layout) == 10, "объектов не 10")
            chk.check(gl, set(layout_by_id) >= set(free_a), "нет свободных A в раскладке")
            chk.check(gl, "starts" in layout_doc and "recon" in layout_doc["starts"]
                      and "executor" in layout_doc["starts"], "нет starts в раскладке")
            chk.check(gl, protocol["layout"] == layout_doc["objects"], "layout в protocol != файлу")

        results = protocol.get("results", [])
        results_by_id = {r["id"]: r for r in results}
        chk.check(group, [r["id"] for r in results] == ["F1", "F2", "F3", "F4", "F5", "F6"],
                  "состав сценариев не Ф1–Ф6")
        expected = rec.get("expected_results", {})
        for fid, exp in expected.items():
            chk.check(group, results_by_id.get(fid, {}).get("passed") is exp,
                      f"{fid}: passed={results_by_id.get(fid, {}).get('passed')} ожидалось {exp}")
        for res in results:
            _check_proof(chk, group, res.get("proof", {}), run_dir, run_id)
        _check_details(chk, group, results_by_id,
                       expect_all_pass=all(expected.values()), kind=rec["kind"])

        attempts = attempts_doc.get("attempts", [])
        chk.check(group, [a.get("attempt") for a in attempts]
                  == ["training", "scored-1", "scored-2"], "нет трёх попыток Ф1")
        for attempt in attempts:
            _check_attempt(chk, group, attempt, set(free_a), layout_by_id)
            if rec["kind"] == "final":
                observed_final_max = max(observed_final_max,
                                         float(attempt.get("max_total_error_m") or 0.0))

        safe = [a for a in attempts if a.get("safe") and a.get("passed")]
        chk.check(group, len(safe) >= 1, "нет безопасной попытки")
        if safe:
            best = max(safe, key=lambda a: (int(a["confirmed_distinct"]),
                                            -float(a["max_total_error_m"]),
                                            -float(a["total_s"])))
            best_by_label[label] = best
            chk.check(group, protocol.get("best_attempt", {}).get("attempt") == best["attempt"],
                      f"best_attempt={protocol.get('best_attempt', {}).get('attempt')} "
                      f"vs правило {best['attempt']}")
            chk.check(group, abs(float(protocol.get("best_attempt", {}).get("total_s", -1))
                                 - float(best["total_s"])) <= 0.001, "best total_s")

    # Сравнение 33: 8 -> 9 колонок
    base = best_by_label.get("33_baseline_8col")
    imp = best_by_label.get("33_improved_9col")
    if base and imp:
        g = "Эксперимент 3.3 (8 -> 9 колонок)"
        chk.check(g, int(imp["confirmed_distinct"]) == 6 and int(base["confirmed_distinct"]) == 6,
                  "подтверждено A не 6/6")
        chk.check(g, float(imp["recon_s"]) > float(base["recon_s"]),
                  "9 колонок должны быть медленнее разведки")
        chk.check(g, float(imp["max_total_error_m"]) <= MAX_RECON_ERROR
                  and float(base["max_total_error_m"]) <= MAX_RECON_ERROR, "ошибка > 0.13")
        chk.check(g, abs(float(imp["min_spot_margin_m"]) - float(base["min_spot_margin_m"])) <= 0.0002,
                  "запас пятна изменился")
        base_protocol = json.loads((report_dir / "результаты" / "33_baseline_8col"
                                    / "protocol.json").read_text(encoding="utf-8"))
        imp_protocol = json.loads((report_dir / "результаты" / "33_improved_9col"
                                   / "protocol.json").read_text(encoding="utf-8"))
        b_res = {r["id"]: r for r in base_protocol["results"]}
        i_res = {r["id"]: r for r in imp_protocol["results"]}
        chk.check(g, b_res["F2"]["passed"] is False and i_res["F2"]["passed"] is True,
                  "Ф2 должен быть FAIL -> PASS")
        chk.check(g, "3/4" in " ".join(b_res["F2"]["details"])
                  and "4/4" in " ".join(i_res["F2"]["details"]), "наблюдаемость 3/4 -> 4/4")

    # Итоговая сводка и логи
    chk.check("Бюджет", observed_final_max <= MAX_RECON_ERROR,
              f"наблюдаемая ошибка {observed_final_max} > {MAX_RECON_ERROR}")
    chk.check("Бюджет", observed_final_max <= RECON_ERROR,
              f"наблюдаемая ошибка {observed_final_max} > верхней оценки {RECON_ERROR}")
    logs = manifest.get("logs", {})
    pytest_log = report_dir / logs.get("pytest", "логи/pytest.txt")
    selftest_log = report_dir / logs.get("selftest", "логи/selftest.txt")
    if chk.check("Логи", pytest_log.is_file(), "нет лога pytest"):
        chk.check("Логи", "passed" in pytest_log.read_text(encoding="utf-8", errors="ignore"),
                  "в логе pytest нет passed")
    if chk.check("Логи", selftest_log.is_file(), "нет лога selftest"):
        chk.check("Логи", "selftest: OK" in selftest_log.read_text(encoding="utf-8", errors="ignore"),
                  "в логе selftest нет OK")

    if verbose:
        groups = {}
        for grp, ok, _ in chk.items:
            passed, total = groups.get(grp, (0, 0))
            groups[grp] = (passed + (1 if ok else 0), total + 1)
        width = max(len(g) for g in groups)
        for grp, (passed, total) in groups.items():
            mark = "OK  " if passed == total else "FAIL"
            print(f"[{mark}] {grp:<{width}}  {passed}/{total}")
        if chk.failed:
            print("\nРАСХОЖДЕНИЯ:")
            for grp, _, detail in chk.failed[:40]:
                print(f"  - [{grp}] {detail}")
        total = len(chk.items)
        passed = total - len(chk.failed)
        print(f"\nИТОГ: {passed}/{total} проверок пройдено"
              + (" — ВСЕ ПРОВЕРКИ ПРОЙДЕНЫ" if chk.ok else " — ЕСТЬ РАСХОЖДЕНИЯ"))
    return chk


def main() -> int:
    here = Path(__file__).resolve().parent
    report_dir = here if (here / "манифест.json").is_file() else here.parent / "Финал"
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    chk = verify(report_dir, verbose=True)
    return 0 if chk.ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
