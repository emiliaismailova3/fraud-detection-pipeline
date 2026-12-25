// The explainable LightGBM model, run in the browser: the same score and the same reasons as src/explain.py
// (tests/test_browser_model.py compares them). Reasons are exact TreeSHAP values, as in LightGBM's pred_contrib.
export function engine(M) {
  const num = v => v === null || v === undefined || v === "" ? NaN : Math.fround(Number(v)), low = (v, cap) => Number.isNaN(v) ? v : Math.min(v, cap);
  function inputs(tx) {   // src/api/main.py to_explainable + src/explain.py to_matrix
    const r = {uid_spent_24h:0, uid_tx_last_1h:0, uid_tx_last_24h:0, card_small_tx_24h:0, card_same_amt_7d:0, uid_prev_tx:0, has_device:0, ip_hidden:0, address_missing:0, match_fails:0, card_risk:.035, ...tx};
    r.amt_cents = Math.round((r.amt - Math.floor(r.amt)) * 1000) / 1000;
    r.amt_to_uid_mean = r.uid_prev_mean_amt ? r.amt / r.uid_prev_mean_amt : null; r.amt_to_uid_max = r.uid_prev_max_amt ? r.amt / r.uid_prev_max_amt : null;
    const p = r.p_emaildomain ?? null, q = r.r_emaildomain ?? null; r.payer_email_missing = p === null ? 1 : 0; r.email_mismatch = q !== null && p !== q ? 1 : 0;
    return M.features.map(f => {
      if (f === "repeat_volume") { const v = M.repeat.map(k => num(r[k])).filter(x => !Number.isNaN(x)); return v.length ? Math.max(M.cap, ...v) : NaN; }
      if (M.categories[f]) { const v = r[f] ?? null; if (v === null) return NaN; const i = M.categories[f].indexOf(v); return i < 0 ? M.categories[f].indexOf("rare") : i; }
      return M.capped.includes(f) ? low(num(r[f]), M.cap) : M.linked.includes(f) ? low(num(r[f]), M.linked_cap) : num(r[f]);
    });
  }
  function goesLeft(kind, cut, v) {
    if (kind & 1) return !Number.isNaN(v) && v >= 0 && cut.includes(v);
    const missing = kind >> 2 & 3; if (Number.isNaN(v) && missing !== 2) v = 0;
    if (missing === 2 && Number.isNaN(v) || missing === 1 && Math.abs(v) <= 1e-35) return !!(kind & 2);
    return cut === null || v <= cut;
  }
  function shap(tree, x, phi) {   // Lundberg et al., path-dependent TreeSHAP
    const [feature, kinds, cuts, left, right, leaf, leafN, nodeN] = tree, count = n => n < 0 ? leafN[~n] : nodeN[n];
    let mean = 0; leaf.forEach((v, i) => mean += v * leafN[i]); mean /= leaf.length > 1 ? nodeN[0] : leafN[0]; phi[phi.length - 1] += mean;
    if (leaf.length < 2) return;
    const unwind = (p, d, i) => {
      const {one, zero} = p[i]; let next = p[d].w;
      for (let j = d - 1; j >= 0; j--) if (one) { const t = p[j].w; p[j].w = next * (d + 1) / ((j + 1) * one); next = t - p[j].w * zero * (d - j) / (d + 1); } else p[j].w = p[j].w * (d + 1) / (zero * (d - j));
      for (let j = i; j < d; j++) { p[j].f = p[j+1].f; p[j].zero = p[j+1].zero; p[j].one = p[j+1].one; }
    };
    const unwound = (p, d, i) => {
      const {one, zero} = p[i]; let next = p[d].w, total = 0;
      for (let j = d - 1; j >= 0; j--) if (one) { const t = next * (d + 1) / ((j + 1) * one); total += t; next = p[j].w - t * zero * (d - j) / (d + 1); } else total += p[j].w / (zero * (d - j) / (d + 1));
      return total;
    };
    (function walk(node, parent, d, zero, one, f) {
      const p = parent.slice(0, d).map(e => ({...e})); p.push({f, zero, one, w:d === 0 ? 1 : 0});
      for (let i = d - 1; i >= 0; i--) { p[i+1].w += one * p[i].w * (i + 1) / (d + 1); p[i].w = zero * p[i].w * (d - i) / (d + 1); }
      if (node < 0) { for (let i = 1; i <= d; i++) phi[p[i].f] += unwound(p, d, i) * (p[i].one - p[i].zero) * leaf[~node]; return; }
      const s = feature[node], hot = goesLeft(kinds[node], cuts[node], x[s]) ? left[node] : right[node], cold = hot === left[node] ? right[node] : left[node];
      let z = 1, o = 1, dd = d; const k = p.findIndex((e, i) => i && e.f === s);
      if (k > 0) { z = p[k].zero; o = p[k].one; unwind(p, d, k); dd = d - 1; }
      walk(hot, p, dd + 1, z * count(hot) / nodeN[node], o, s); walk(cold, p, dd + 1, z * count(cold) / nodeN[node], 0, s);
    })(0, [], 0, 1, 1, -1);
  }
  return tx => {
    const x = inputs(tx), phi = new Float64Array(M.features.length + 1); M.trees.forEach(t => shap(t, x, phi));
    const by = Object.fromEntries(M.features.map((f, i) => [f, phi[i]])), p = 1 / (1 + Math.exp(-phi.reduce((a, b) => a + b, 0)));
    const reasons = Object.entries(M.groups).map(([group, fs]) => ({group, contribution:Math.round(fs.reduce((s, f) => s + by[f], 0) * 1000) / 1000, main_feature:fs.reduce((a, b) => Math.abs(by[b]) > Math.abs(by[a]) ? b : a)})).sort((a, b) => b.contribution - a.contribution);
    return {risk_score:Math.round(p * 1e5) / 1e5, band:p >= M.high ? "high" : p >= M.medium ? "medium" : "low", review_priority:Math.round(p * tx.amt * 100) / 100, reasons};
  };
}
