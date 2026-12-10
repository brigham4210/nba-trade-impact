// Trade simulator in JavaScript, for the standalone HTML file (nti/export_html.py).
// Mirrors nti/simulate.py (scale, team_rating, simulate) and the JSON shapes of nti/app.py,
// using the data snapshot in window.SNAPSHOT. Checked against Python by nti/export_html.py --check.
'use strict';
(function (root) {
  function makeModel(S) {
    const C = S.constants;  // TEAM_MIN, MAX_MIN, REPLACEMENT, REPLACEMENT_ID, ROTATION_GAMES
    const rating = new Map(S.ratings.map(r => [r.id, r.total]));
    const byId = new Map(S.players.map(p => [p.id, p]));
    const rate = id => (rating.has(id) ? rating.get(id) : C.REPLACEMENT);

    // Rotation rows for a team: {id, name, exp_min, injured}, in the same order as Python.
    function rotation(team, healthy) {
      return (S.rotations[team] || []).map(r => ({
        id: r.id, name: r.name, injured: r.injured, exp_min: healthy ? r.exp_min_healthy : r.exp_min,
      }));
    }

    // nti.simulate.scale: fit expected minutes to TEAM_MIN.
    function scale(rot) {
      const m = rot.map(r => r.exp_min);
      const sum = m.reduce((a, b) => a + b, 0);
      if (sum <= 0) return rot.map(r => ({ ...r, proj_min: 0 }));
      if (sum > C.TEAM_MIN) {
        const order = m.map((v, i) => i).sort((a, b) => (m[b] - m[a]) || (a - b));  // stable, largest first
        let left = C.TEAM_MIN;
        const out = new Array(m.length).fill(0);
        for (const i of order) { out[i] = Math.min(m[i], C.MAX_MIN, left); left -= out[i]; }
        return rot.map((r, i) => ({ ...r, proj_min: out[i] }));
      }
      const capped = rot.map(r => ({ ...r, proj_min: Math.min(r.exp_min, C.MAX_MIN) }));
      const gap = C.TEAM_MIN - capped.reduce((a, r) => a + r.proj_min, 0);
      if (gap > 1e-6) capped.push({ id: C.REPLACEMENT_ID, name: '(replacement-level minutes)', exp_min: 0, injured: false, proj_min: gap });
      return capped;
    }

    const teamRating = rot => rot.reduce((a, r) => a + r.proj_min / 48 * rate(r.id), 0);

    // nti.simulate.simulate + nti.app.simulate (warnings, rows).
    function simulate(body) {
      const raw = body.moves || [];
      if (!raw.length) throw new Error('Add at least one player move.');
      const healthy = !!body.healthy;
      const moves = [], seen = new Set();
      for (const m of raw) {
        const p = byId.get(Number(m.player_id));
        if (!p) throw new Error('Pick a player for every move.');
        if (!S.teams.some(t => t.abbr === m.from) || !S.teams.some(t => t.abbr === m.to)) throw new Error(`Pick both teams for ${p.name}.`);
        if (m.from === m.to) throw new Error(`${p.name}: the old and new team are the same.`);
        if (seen.has(p.id)) throw new Error(`${p.name} is in the trade twice.`);
        seen.add(p.id);
        if (!(p.teams || []).includes(m.from)) throw new Error(`${p.name} has not played for ${m.from} this season.`);
        moves.push({ player_id: p.id, from: m.from, to: m.to });
      }
      const teams = [...new Set(moves.flatMap(m => [m.from, m.to]))].sort();
      const rots = Object.fromEntries(teams.map(t => [t, rotation(t, healthy)]));
      const warnings = [], out = [];
      for (const t of teams) {
        const before = scale(rots[t]);
        const leaving = new Set(moves.filter(m => m.from === t).map(m => m.player_id));
        let after = rots[t].filter(r => !leaving.has(r.id));
        const incoming = moves.filter(m => m.to === t);
        for (const m of incoming) {
          const row = rots[m.from].find(r => r.id === m.player_id);
          if (row) after.push(row);
        }
        after = scale(after);
        const rb = teamRating(before), ra = teamRating(after);
        const beforeMin = new Map(before.map(r => [r.id, r.proj_min]));
        const inIds = new Set(incoming.map(m => m.player_id));
        for (const id of inIds) {
          if (!after.some(r => r.id === id)) warnings.push(`${byId.get(id).name} has not played for his old team in its last ${C.ROTATION_GAMES} games, so he is left out of the new rotation.`);
        }
        const rows = [];
        const sorted = after.map((r, i) => [r, i]).sort((a, b) => (b[0].proj_min - a[0].proj_min) || (a[1] - b[1])).map(x => x[0]);
        for (const p of sorted) {
          const injuredNew = inIds.has(p.id) && p.injured && p.proj_min <= 0.05;
          if (injuredNew) warnings.push(`${p.name} is currently out (5+ straight games missed), so he gets 0 minutes with his new team. Tick "Everyone healthy" to see the trade once he is back.`);
          if (p.proj_min <= 0.05 && !injuredNew) continue;
          rows.push({ id: p.id, name: p.name, min: round(p.proj_min, 1), min_before: round(beforeMin.get(p.id) || 0, 1),
            rating: round(rate(p.id), 2), new: inIds.has(p.id), out: injuredNew, replacement: p.id === C.REPLACEMENT_ID });
        }
        out.push({ abbr: t, before: round(rb, 2), after: round(ra, 2), roster_change: round(ra - rb, 2),
          expected_change: round(S.shrink_factor * (ra - rb), 2), rotation: rows,
          in: [...inIds].map(id => byId.get(id).name), out: moves.filter(m => m.from === t).map(m => byId.get(m.player_id).name) });
      }
      out.sort((a, b) => b.expected_change - a.expected_change);
      return { date: S.date, healthy, shrink_factor: S.shrink_factor, teams: out, warnings };
    }

    function round(x, d) { const f = 10 ** d; return Math.round(x * f) / f; }

    function api(path, body) {
      const p = path.split('?')[0];
      return new Promise((resolve, reject) => {
        try {
          if (p === '/api/meta') resolve({ season: S.season, latest_game: S.latest_game, shrink_factor: S.shrink_factor, teams: S.teams });
          else if (p === '/api/players') resolve(S.players.map(({ teams, ...rest }) => rest));
          else if (p === '/api/ratings') resolve(S.ratings);
          else if (p === '/api/simulate') resolve(simulate(body || {}));
          else reject(new Error('This standalone file is a snapshot. Regenerate it to get newer games.'));
        } catch (e) { reject(e); }
      });
    }
    return { scale, simulate, api };
  }

  if (typeof module !== 'undefined') module.exports = { makeModel };
  if (root && root.SNAPSHOT) root.LOCAL_API = makeModel(root.SNAPSHOT).api;
})(typeof window !== 'undefined' ? window : null);
