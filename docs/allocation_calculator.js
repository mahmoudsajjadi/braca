"use strict";

function storageAllocation(rows, columns, baseBits, adapterBits, budgetPercent, basePercent) {
  const rankLimit = Math.min(rows, columns);
  const budget = Math.floor(rows * columns * 4 * budgetPercent / 100);
  const factorBytes = (bits) => Math.ceil((rows + columns) * bits / 8) + (bits < 16 ? 8 : 0);
  const baseUnit = factorBytes(baseBits);
  const adapterUnit = factorBytes(adapterBits);
  const baseRank = Math.min(rankLimit, Math.floor(budget * basePercent / 100 / baseUnit));
  const baseBytes = baseRank * baseUnit;
  const adapterRank = Math.min(rankLimit, Math.floor((budget - baseBytes) / adapterUnit));
  const adapterBytes = adapterRank * adapterUnit;
  return {
    budget, baseRank, adapterRank, baseBytes, adapterBytes,
    rankOfSum: Math.min(rankLimit, baseRank + adapterRank),
    unused: budget - baseBytes - adapterBytes,
  };
}

function matrixCrossover(rows, columns, baseBits, adapterBits, budget, evidence) {
  const limit = Math.min(rows, columns);
  const values = (name) => {
    const series = evidence[name];
    if (!Array.isArray(series) || series.length !== limit ||
        series.some((value) => typeof value !== "number" || !Number.isFinite(value) || value < 0)) {
      throw new Error(name + " needs " + limit + " finite nonnegative entries.");
    }
    return series;
  };
  const spectrum = values("singular_values");
  if (spectrum.some((value, i) => i > 0 && value > spectrum[i - 1])) {
    throw new Error("Enter singular values in descending order.");
  }
  const gains = values("adapter_gains");
  const s = baseBits < 32 ? values("base_column_steps") : [];
  const t = baseBits < 32 ? values("base_row_steps") : [];
  const cost = (bits) => Math.ceil((rows + columns) * bits / 8) + (bits < 16 ? 8 : 0);
  const cb = cost(baseBits);
  const ca = cost(adapterBits);
  const tail = Array(limit + 1).fill(0);
  const rounding = [0];
  const gain = [0];
  const usefulRank = [0];
  for (let i = limit - 1; i >= 0; --i) tail[i] = tail[i + 1] + spectrum[i] ** 2;
  for (let i = 0; i < limit; ++i) {
    const left = rows * (s[i] ?? 0) ** 2;
    const right = columns * (t[i] ?? 0) ** 2;
    rounding.push(rounding[i] + (left + spectrum[i] ** 2 * right) / 12 + left * right / 144);
    gain.push(gain[i] + gains[i]);
    usefulRank.push(gains[i] > 0 ? i + 1 : usefulRank[i]);
  }
  let best = { objective: Infinity, bytes: Infinity };
  for (let k = 0; k <= Math.min(limit, Math.floor(budget / cb)); ++k) {
    const r = usefulRank[Math.min(limit, Math.floor((budget - cb * k) / ca))];
    const objective = tail[k] + rounding[k] - gain[r];
    const bytes = cb * k + ca * r;
    if (objective < best.objective || (objective === best.objective && bytes < best.bytes)) {
      best = { k, r, objective, bytes };
    }
  }
  const allotment = budget - ca * best.r;
  const candidate = Math.min(limit, Math.floor(allotment / cb));
  const reference = Math.min(limit, Math.floor(allotment / cost(32)));
  return { ...best, candidate, reference, candidateError: tail[candidate] + rounding[candidate],
           referenceError: tail[reference] };
}

if (typeof module !== "undefined") module.exports = { storageAllocation, matrixCrossover };

if (typeof document !== "undefined") {
  const form = document.getElementById("rank-calculator");
  const { rows, columns, baseBits, adapterBits, budget, allocation } = form.elements;
  const byId = (id) => document.getElementById(id);
  const kib = new Intl.NumberFormat(undefined, { minimumFractionDigits: 1, maximumFractionDigits: 1 });
  function refresh() {
    byId("budget-percent").value = budget.value + "%";
    byId("allocation-percent").value = allocation.value + "%";
    if (!form.checkValidity()) {
      byId("ranks").hidden = true;
      byId("calculator-status").textContent = "Enter whole matrix dimensions from 1 to 16,384.";
      return;
    }
    const r = storageAllocation(+rows.value, +columns.value, +baseBits.value, +adapterBits.value,
                                +budget.value, +allocation.value);
    byId("ranks").hidden = false;
    byId("calculator-status").textContent = "";
    const evidence = byId("crossover-input").value.trim();
    const diagnostic = byId("crossover-result");
    diagnostic.textContent = "";
    if (evidence) {
      try {
        const c = matrixCrossover(+rows.value, +columns.value, +baseBits.value,
                                  +adapterBits.value, r.budget, JSON.parse(evidence));
        const relation = c.candidateError < c.referenceError ? "lower" :
                         c.candidateError > c.referenceError ? "higher" : "equal";
        diagnostic.textContent = "Modeled split: base rank " + c.k + ", adapter rank " + c.r +
          ". At equal base allotment, candidate rank " + c.candidate + " has " + relation +
          " predicted squared error than fp32 rank " + c.reference + " (" +
          c.candidateError.toPrecision(4) + " vs. " + c.referenceError.toPrecision(4) + ").";
      } catch (error) {
        diagnostic.textContent = error.message;
      }
    }
    byId("base-rank").value = r.baseRank;
    byId("adapter-rank").value = r.adapterRank;
    byId("budget-kib").value = kib.format(r.budget / 1024) + " KiB";
    byId("summed-rank").value = r.rankOfSum;
    for (const [id, bytes] of [["base-bar", r.baseBytes], ["adapter-bar", r.adapterBytes], ["unused-bar", r.unused]]) {
      byId(id).style.width = (r.budget ? 100 * bytes / r.budget : 0) + "%";
      byId(id).title = bytes.toLocaleString() + " bytes";
    }
    byId("allocation-bar").setAttribute("aria-label",
      "Base " + r.baseBytes + " bytes, adapter " + r.adapterBytes + " bytes, unused " + r.unused + " bytes");
  }
  form.addEventListener("input", refresh);
  form.addEventListener("submit", (event) => event.preventDefault());
  refresh();
}
