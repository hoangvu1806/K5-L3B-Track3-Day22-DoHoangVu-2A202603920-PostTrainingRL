"""Pass-at-k and paired, family-stratified intervals."""

import math
import random


def _is_int(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_nonempty_str(value) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _is_finite_number(value) -> bool:
    return not isinstance(value, bool) and isinstance(value, (int, float)) and math.isfinite(value)


def pass_at_k(n: int, c: int, k: int) -> float:
    """Trả ước lượng pass@k, xem slide 89–90.

    n, c, k là int, không nhận bool. Đòi 1 ≤ k ≤ n và 0 ≤ c ≤ n,
    ngoài miền gây ValueError. Lấy một trừ xác suất rút k mẫu sai
    không hoàn lại trong n mẫu có c đúng, xác suất đó bằng 0 khi n-c < k.
    Trả float. Ví dụ n=4, c=2, k=2 cho 5/6.
    """
    if not (_is_int(n) and _is_int(c) and _is_int(k)):
        raise ValueError("n, c, k must be ints")
    if not (1 <= k <= n and 0 <= c <= n):
        raise ValueError("Require 1 <= k <= n and 0 <= c <= n")
    if n - c < k:
        return 1.0
    return float(1.0 - math.comb(n - c, k) / math.comb(n, k))


def paired_bootstrap(a: dict[str, float], b: dict[str, float], families: dict[str, str],
                     iters: int = 2000, seed: int = 2209) -> tuple[float, float, float]:
    """Trả (mean(a-b), lo 95%, hi 95%), xem slide 90 và 93.

    Ba dict phải có cùng tập ID str khác rỗng và ít nhất một ID. a và b
    chứa số hữu hạn, families chứa tên họ str khác rỗng. iters là int
    dương, seed là int, không nhận bool cho tham số số. Đầu vào sai gây
    ValueError. Sắp họ rồi ID theo thứ tự từ điển. Trong mỗi vòng, từ
    cùng một random.Random(seed), mỗi họ m ID lấy m lần với hoàn lại
    bằng randrange(m), dùng cùng ID cho a và b. Tính trung bình delta
    trên toàn bộ ID đã lấy, nên họ góp theo số ID của nó. Điểm ước lượng
    dùng toàn bộ cặp gốc, không lấy trung bình các vòng.
    Sắp các trung bình vòng, dùng chỉ số zero-based ceil(p*iters)-1 với
    p=0.025 và 0.975, không nội suy hay làm tròn giá trị trả về. Với
    2000 vòng, chỉ số là 49 và 1949. Nếu mọi delta là 0.25, cả ba số
    trả về đều bằng 0.25, kể cả họ một phần tử.
    """
    if not (isinstance(a, dict) and isinstance(b, dict) and isinstance(families, dict)):
        raise ValueError("a, b, and families must be dicts")
    if not a or set(a.keys()) != set(b.keys()) or set(a.keys()) != set(families.keys()):
        raise ValueError("a, b, and families must be non-empty with identical keys")
    if not _is_int(iters) or iters < 1:
        raise ValueError("iters must be a positive int")
    if not _is_int(seed):
        raise ValueError("seed must be an int")

    by_family: dict[str, list[str]] = {}
    for item_id in a:
        if not _is_nonempty_str(item_id):
            raise ValueError("IDs must be non-empty strings")
        if not _is_finite_number(a[item_id]) or not _is_finite_number(b[item_id]):
            raise ValueError("Values in a and b must be finite numbers")
        fam = families[item_id]
        if not _is_nonempty_str(fam):
            raise ValueError("Family names must be non-empty strings")
        by_family.setdefault(fam, []).append(item_id)

    family_deltas: list[list[float]] = []
    all_deltas: list[float] = []
    for fam in sorted(by_family.keys()):
        ids_sorted = sorted(by_family[fam])
        deltas = [float(a[i]) - float(b[i]) for i in ids_sorted]
        family_deltas.append(deltas)
        all_deltas.extend(deltas)

    total_n = len(all_deltas)
    point_est = sum(all_deltas) / total_n

    rng = random.Random(seed)
    boot_means: list[float] = []
    for _ in range(iters):
        total = 0.0
        for deltas in family_deltas:
            m = len(deltas)
            for _ in range(m):
                total += deltas[rng.randrange(m)]
        boot_means.append(total / total_n)

    boot_means.sort()
    lo_idx = math.ceil(0.025 * iters) - 1
    hi_idx = math.ceil(0.975 * iters) - 1
    return float(point_est), float(boot_means[lo_idx]), float(boot_means[hi_idx])


def _compute_metrics(id_entries: list[tuple[list[dict], dict]], k_vals: list[int]) -> dict:
    out: dict[str, float] = {}
    num_ids = len(id_entries)
    for k in k_vals:
        out[f"pass_at_{k}"] = float(
            sum(pass_at_k(len(sampled), sum(r["correct"] for r in sampled), k) for sampled, _ in id_entries) / num_ids
        )
    out["greedy_accuracy"] = float(sum(greedy["correct"] for _, greedy in id_entries) / num_ids)

    all_rows = [row for sampled, greedy in id_entries for row in (*sampled, greedy)]
    n_rows = len(all_rows)
    out["format_rate"] = float(sum(1 for r in all_rows if r["formatted"]) / n_rows)
    out["truncation_rate"] = float(sum(1 for r in all_rows if r["truncated"]) / n_rows)
    out["mean_length"] = float(sum(r["length"] for r in all_rows) / n_rows)
    return out


def summarize(rows: list[dict], k_list=(1, 4)) -> dict:
    """Gộp completion đã chấm theo checkpoint và họ, xem slide 87–91.

    Mỗi dòng có checkpoint, family, id là str khác rỗng, sample_idx
    int không âm, greedy/formatted/truncated là bool, correct là int 0
    hoặc 1, length là int không âm. Mỗi cặp checkpoint và id có một họ,
    ít nhất một mẫu thường và đúng một greedy. Không trùng sample_idx
    trong cặp. k_list là dãy int dương duy nhất, k ≤ số mẫu thường của
    mọi cặp. Schema hoặc miền sai gây ValueError. Rows rỗng trả {}.
    Trả dict checkpoint theo thứ tự tên. Mỗi checkpoint có pass_at_<k>
    (trung bình đều pass@k của từng id trên mẫu thường), greedy_accuracy
    (trung bình correct trên greedy), format_rate, truncation_rate và
    mean_length (trung bình đều trên mọi dòng gồm greedy), và by_family.
    by_family sắp theo tên họ và dùng các khóa số tương tự trên mỗi họ.
    Không làm tròn. Ví dụ bốn mẫu thường, hai correct, một greedy đúng
    có pass_at_1=0.5, pass_at_4=1.0 và greedy_accuracy=1.0.
    """
    if not isinstance(rows, list):
        raise ValueError("rows must be a list")
    if isinstance(k_list, (str, bytes, dict)):
        raise ValueError("k_list must be a sequence of positive ints")
    try:
        k_vals = list(k_list)
    except TypeError as exc:
        raise ValueError("k_list must be iterable") from exc
    if not all(_is_int(k) and k >= 1 for k in k_vals) or len(set(k_vals)) != len(k_vals):
        raise ValueError("k_list must contain unique positive ints")

    if not rows:
        return {}

    grouped: dict[str, dict[str, list[dict]]] = {}
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Each row must be a dict")
        ckpt = row.get("checkpoint")
        fam = row.get("family")
        item_id = row.get("id")
        sample_idx = row.get("sample_idx")
        greedy = row.get("greedy")
        formatted = row.get("formatted")
        truncated = row.get("truncated")
        correct = row.get("correct")
        length = row.get("length")

        if not (_is_nonempty_str(ckpt) and _is_nonempty_str(fam) and _is_nonempty_str(item_id)):
            raise ValueError("checkpoint, family, and id must be non-empty strings")
        if not (_is_int(sample_idx) and sample_idx >= 0):
            raise ValueError("sample_idx must be a non-negative int")
        if not (isinstance(greedy, bool) and isinstance(formatted, bool) and isinstance(truncated, bool)):
            raise ValueError("greedy, formatted, and truncated must be bool")
        if not (_is_int(correct) and correct in (0, 1)):
            raise ValueError("correct must be int 0 or 1")
        if not (_is_int(length) and length >= 0):
            raise ValueError("length must be a non-negative int")

        grouped.setdefault(ckpt, {}).setdefault(item_id, []).append(row)

    result: dict[str, dict] = {}
    for ckpt in sorted(grouped.keys()):
        all_entries: list[tuple[list[dict], dict]] = []
        by_fam_entries: dict[str, list[tuple[list[dict], dict]]] = {}

        for item_id, item_rows in grouped[ckpt].items():
            fams = {r["family"] for r in item_rows}
            if len(fams) != 1:
                raise ValueError(f"Multiple families for ({ckpt!r}, {item_id!r})")
            fam = next(iter(fams))

            indices = [r["sample_idx"] for r in item_rows]
            if len(set(indices)) != len(indices):
                raise ValueError(f"Duplicate sample_idx for ({ckpt!r}, {item_id!r})")

            sampled = [r for r in item_rows if not r["greedy"]]
            greedies = [r for r in item_rows if r["greedy"]]
            if not sampled or len(greedies) != 1:
                raise ValueError(f"Need >=1 sampled and exactly 1 greedy row for ({ckpt!r}, {item_id!r})")
            if any(k > len(sampled) for k in k_vals):
                raise ValueError(f"k exceeds sampled count for ({ckpt!r}, {item_id!r})")

            entry = (sampled, greedies[0])
            all_entries.append(entry)
            by_fam_entries.setdefault(fam, []).append(entry)

        summary = _compute_metrics(all_entries, k_vals)
        summary["by_family"] = {
            fam: _compute_metrics(by_fam_entries[fam], k_vals)
            for fam in sorted(by_fam_entries.keys())
        }
        result[ckpt] = summary

    return result
