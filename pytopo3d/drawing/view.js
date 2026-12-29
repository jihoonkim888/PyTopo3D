/* Conditions and a design on a turning table. picture.py draws the same picture to a file.
   Browsers keep about sixteen WebGL contexts alive and drop the oldest. All drawings of a
   page share one stage, and each keeps its last picture on a plain canvas of its own. */
async function show(root, packed) {
  const canvas = root.querySelector("canvas"), page = canvas.getContext("2d");
  const zipped = Uint8Array.from(atob(packed), c => c.charCodeAt(0));
  const stream = new Blob([zipped]).stream().pipeThrough(new DecompressionStream("gzip"));
  const data = await new Response(stream).arrayBuffer();

  // Data ------------------------------------------------------------------------------
  const start = 4 + new DataView(data).getUint32(0, true);
  const D = JSON.parse(new TextDecoder().decode(new Uint8Array(data, 4, start - 4)));
  const TYPES = {H: Uint16Array, I: Uint32Array, b: Int8Array};
  // The bytes of every number are stored apart, as differences to the row before.
  function array([offset, type, rows, columns]) {
    const Type = TYPES[type], size = Type.BYTES_PER_ELEMENT, count = rows*columns;
    const from = new Uint8Array(data, start + offset, count*size), bytes = new Uint8Array(count*size);
    for (let c = 0, k = 0; c < columns; c++) for (let b = 0; b < size; b++) for (let r = 0; r < rows; r++)
      bytes[(r*columns + c)*size + b] = from[k++];
    const out = new Type(bytes.buffer);
    for (let i = columns; i < count; i++) out[i] += out[i - columns];
    return out;
  }
  // Positions span the box and one cell around it.
  const place = (p, i) => [0, 1, 2].map(j => p[3*i + j]/65535*(D.box[j] + 2) - 1);

  // Colours ---------------------------------------------------------------------------
  const rgba = text => (text.match(/[\d.]+/g) || []).map(Number);
  const bright = c => (.3*c[0] + .6*c[1] + .1*c[2])/255;
  function around() {                                  // the page behind the drawing
    for (let e = root.parentElement; e; e = e.parentElement) {
      const c = rgba(getComputedStyle(e).backgroundColor);
      if (c.length == 3 || c[3] > .5) return {dark: bright(c) < .43, paper: c.slice(0, 3).map(x => x/255)};
    }
    return {dark: bright(rgba(getComputedStyle(root.parentElement).color)) > .6};
  }
  const behind = D.theme == "auto" ? around() : {dark: D.theme == "dark"}, dark = behind.dark;
  const C = dark
    ? {paper: [.051, .067, .09], pen: [1, 1, 1], space: [.43, .463, .506], far: [.188, .212, .239], hidden: [.6, .6, .62]}
    : {paper: [1, 1, 1], pen: [0, 0, 0], space: [.64, .64, .64], far: [.86, .86, .86], hidden: [.45, .45, .45]};
  C.axes = C.space.map((x, i) => (x + C.pen[i])/2);
  if (behind.paper) C.paper = behind.paper;
  root.classList.toggle("dark", dark);
  if (D.theme == "auto") root.style.background = "none";

  // Vectors ---------------------------------------------------------------------------
  const sub = (a, b) => a.map((x, i) => x - b[i]), dot = (a, b) => a.reduce((s, x, i) => s + x*b[i], 0);
  const unit = a => { const l = Math.hypot(...a) || 1; return a.map(x => x/l); };
  const cross = (a, b) => [a[1]*b[2] - a[2]*b[1], a[2]*b[0] - a[0]*b[2], a[0]*b[1] - a[1]*b[0]];
  const mix = (...parts) => parts[0][1].map((_, i) => parts.reduce((s, [t, a]) => s + t*a[i], 0));  // the sum of t a over all [t, a]
  function camera(azimuth, elevation) {                // to the right, upwards, towards the viewer
    const a = azimuth*Math.PI/180, e = elevation*Math.PI/180;
    const eye = [Math.cos(a)*Math.cos(e), Math.sin(a)*Math.cos(e), Math.sin(e)], right = [-Math.sin(a), Math.cos(a), 0];
    return [right, cross(eye, right), eye];
  }

  // The shared stage ------------------------------------------------------------------
  const VERTEX = `
    layout(location=0) in vec3 p; layout(location=1) in vec4 q;
    uniform mat3 B; uniform vec3 middle, size; uniform vec4 V; uniform vec2 px; uniform float grow, reach, tall, lift;
    out float h, t; out vec3 n, w;
    void main() {
      w = p*(size + 2.) - 1.; w.z *= tall; vec3 a = B*(w - middle), m = B*q.xyz;
      gl_Position = vec4(a.xy*V.xy + V.zw + normalize(m.xy + 1e-6)*grow*px, -a.z/reach - lift, 1.);
      h = w.z; t = q.w; n = q.xyz; }`;
  const FRAGMENT = `
    in float h, t; in vec3 n, w; out vec4 o;
    uniform mat3 B; uniform vec3 paper, pen; uniform vec2 centre;
    uniform float dz, dpr, lit, night, cell; uniform int kind;
    float leg(float x, float a, float b, float c, float d) { return clamp((x - a)/(b - a), 0., 1.)*(d - c); }
    float dusk(float x) {                              // the grey on dark paper for the one on white
      return .08 + leg(x, .07, .18, .08, .11) + leg(x, .18, .40, .11, .20) + leg(x, .40, .66, .20, .36)
        + leg(x, .66, .85, .36, .55) + leg(x, .85, .96, .55, .68); }
    void main() {
      if (kind == 1) { o = vec4(pen, 1.); return; }    // an outline
      if (kind == 2 || kind == 3) {                    // a block, hatched if it is held
        vec2 d = gl_FragCoord.xy/dpr - centre;
        float away = abs(fract((d.x - d.y)/7.21) - .5)*5.1*dpr;
        o = vec4(kind == 3 && t > .5 ? mix(pen, paper, smoothstep(.5*dpr - .5, .5*dpr + .5, away)) : paper, 1.); return; }
      if (kind == 4) {                                 // dashes around a region to leave empty
        if (abs(fract(dot(w, vec3(1., .93, .87))*cell/dpr/7.) - .5) > .28) discard;
        o = vec4(pen, 1.); return; }
      vec3 m = normalize(B*n); float z = max(m.z, .03);
      float rise = max(length(vec2(B[2][0], B[2][1]) - B[2][2]*m.xy/z)/cell/dz, 1e-6);
      float line = 1. - smoothstep(.475*dpr - .5, .475*dpr + .5, abs(fract(h/dz) - .5)/rise);
      line *= smoothstep(3., 8., 1./rise/dpr)*(1. - smoothstep(.955, .985, abs(normalize(n).z)));
      float shaded = step(h, lit), grey = night > .5 ? dusk(t) : t;
      o = vec4(mix(mix(paper, vec3(grey), shaded), pen, line*mix(1., .6, shaded)), 1.); }`;
  function stage() {
    const known = window.pytopo3dStage;
    if (known && !known.gl.isContextLost()) return known;
    const canvas = document.createElement("canvas"), gl = canvas.getContext("webgl2", {antialias: true, stencil: true});
    if (!gl) return null;
    function program(vertex, fragment) {
      const p = gl.createProgram(), at = {};
      for (const [type, source] of [[gl.VERTEX_SHADER, vertex], [gl.FRAGMENT_SHADER, fragment]]) {
        const s = gl.createShader(type);
        gl.shaderSource(s, "#version 300 es\nprecision highp float;\n" + source); gl.compileShader(s); gl.attachShader(p, s);
      }
      gl.linkProgram(p);
      if (!gl.getProgramParameter(p, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(p));
      return {use: () => gl.useProgram(p), set: (name, kind, ...v) => gl["uniform" + kind](at[name] ??= gl.getUniformLocation(p, name), ...v)};
    }
    const body = program(VERTEX, FRAGMENT);
    const flat = program(`layout(location=0) in vec3 p; layout(location=1) in vec3 c; out vec3 k; void main() { gl_Position = vec4(p, 1.); k = c; }`,
      `in vec3 k; out vec4 o; void main() { o = vec4(k, 1.); }`);
    const strip = gl.createVertexArray(), ink = gl.createBuffer();
    gl.bindVertexArray(strip); gl.bindBuffer(gl.ARRAY_BUFFER, ink);
    for (const i of [0, 1]) { gl.enableVertexAttribArray(i); gl.vertexAttribPointer(i, 3, gl.FLOAT, false, 24, 12*i); }
    gl.bindVertexArray(null);
    return window.pytopo3dStage = {canvas, gl, body, flat, strip, ink};
  }
  let G, gl, loaded = null;                            // what this drawing keeps on the stage
  function load(mesh) {
    const buffers = [], a = gl.createVertexArray();
    const put = (target, values) => { const b = gl.createBuffer(); buffers.push(b); gl.bindBuffer(target, b); gl.bufferData(target, values, gl.STATIC_DRAW); };
    const faces = array(mesh.f);
    gl.bindVertexArray(a);
    put(gl.ARRAY_BUFFER, array(mesh.v)); gl.enableVertexAttribArray(0); gl.vertexAttribPointer(0, 3, gl.UNSIGNED_SHORT, true, 6, 0);
    put(gl.ARRAY_BUFFER, array(mesh.q)); gl.enableVertexAttribArray(1); gl.vertexAttribPointer(1, 4, gl.BYTE, true, 4, 0);
    put(gl.ELEMENT_ARRAY_BUFFER, faces); gl.bindVertexArray(null);
    return {...mesh, a, buffers, count: faces.length, type: faces.BYTES_PER_ELEMENT == 4 ? gl.UNSIGNED_INT : gl.UNSIGNED_SHORT};
  }
  function ready() {                                   // again after a lost context or a time off the page
    G = stage(); if (!G) return false;
    if (loaded && loaded.on == G) return true;
    gl = G.gl;
    const each = list => list.map(m => m.f ? load(m) : m);
    loaded = {on: G, states: each(D.states), blocks: each(D.blocks), reserved: each(D.reserved), passages: each(D.passages), space: load(D.space)};
    return true;
  }
  function release() {
    if (loaded && !loaded.on.gl.isContextLost())
      for (const m of [...loaded.states, ...loaded.blocks, ...loaded.reserved, ...loaded.passages, loaded.space])
        if (m.a) { gl.deleteVertexArray(m.a); m.buffers.forEach(b => gl.deleteBuffer(b)); }
    loaded = null;
  }
  const cuts = D.states.map(s => {                     // where the box cuts a state
    if (!s.r) return [];
    const p = array(s.r); let i = 0;
    return s.k.map(([count, axis, way]) => ({normal: [0, 1, 2].map(j => j == axis ? way : 0), points: Array.from({length: count}, () => place(p, i++))}));
  });

  // The view --------------------------------------------------------------------------
  let [azimuth, elevation] = D.view, W = 0, H = 0, dpr = 1, scale = 1, up = 0;
  let now = {state: D.states.length - 1, lit: 1e9, tall: 1};
  const middle = D.box.map(x => x/2), reach = Math.hypot(...D.box)*1.2, long = Math.max(...D.box)*.115;
  const corners = Array.from({length: 8}, (_, i) => [i & 1, i >> 1 & 1, i >> 2 & 1].map((b, j) => b*D.box[j]));
  function tips(load, i, B) {                          // an arrow that points at the viewer is drawn longer
    const p = load.points[i], d = load.directions[i], longer = Math.max(1, .72/Math.max(Math.hypot(dot(d, B[0]), dot(d, B[1])), .2));
    const way = d.map(x => x*long*load.size*longer);
    return load.push ? [sub(p, way), p] : [p, p.map((x, j) => x + way[j])];
  }
  // Points along the curved arrow of a torque up to its tip, first as the page shows them and then where they are, and the
  // direction across their plane. One seen from its side leans towards the viewer on the page. The head lies next to the
  // viewer, unless the arrow stands on a face or its cells leave it no choice.
  function arc(turn, B) {
    const eye = B[2], s = dot(turn.axis, eye), off = (a, axis) => unit(mix([1, a], [-dot(a, axis), axis]));
    const centre = turn.ends ? mix([1, turn.centre], [turn.ends[s > 0 ? 1 : 0], turn.axis]) : turn.centre;
    let axis = turn.axis, span = 270, first = turn.start;
    if (Math.abs(s) < .3) axis = mix([Math.sqrt(1 - .3*.3), off(axis, eye)], [s >= 0 ? .3 : -.3, eye]);
    if (turn.normal) { span = 180; first = cross(turn.normal, axis); }
    else if (!first) {
      const near = off(Math.hypot(...cross(axis, eye)) > 1e-3 ? eye : B[1].map(x => -x), axis), back = (15 - 270)*Math.PI/180;
      first = mix([Math.cos(back), near], [Math.sin(back), cross(axis, near)]);
    }
    const around = axis => {
      const x = off(first, axis), y = cross(axis, x), r = turn.radius;
      return Array.from({length: span/5 + 1}, (_, i) => mix([1, centre], [r*Math.cos(i*Math.PI/36), x], [r*Math.sin(i*Math.PI/36), y]));
    };
    const real = turn.normal ? axis : turn.axis;       // an arch leans over its face, any other arrow stays in its plane
    return [around(axis), around(real), real];
  }
  const solid = array(D.solid.cells), grid = D.solid.shape, cell = grid.map((n, i) => D.box[i]/n), half = Math.min(...cell)/2;
  function open(p, eye) {                              // whether the space leaves a point in sight, but for a grazed step
    for (let k = 2, met = 0; k <= 2.5*(grid[0] + grid[1] + grid[2]); k++) {
      const at = p.map((v, i) => Math.floor((v + eye[i]*half*k)/cell[i])), [x, y, z] = at;
      if (at.some((v, i) => v < 0 && eye[i] <= 0 || v >= grid[i] && eye[i] >= 0)) break;  // it does not come back
      if (x >= 0 && y >= 0 && z >= 0 && x < grid[0] && y < grid[1] && z < grid[2] && solid[(x*grid[1] + y)*grid[2] + z] && ++met > 2) return false;
    }
    return true;
  }
  const shapes = corners.map(p => sub(p, middle)), arrows = D.loads.flatMap(l => l.points.map((_, i) => [l, i]));
  const reaching = B => shapes.concat(arrows.flatMap(([l, i]) => tips(l, i, B)).concat(D.turns.flatMap(t => arc(t, B)[0])).map(p => sub(p, middle)));
  let first = 0, fitted = null;
  function limits(e) {                                 // the largest scale with room for every direction, and the height it needs
    let x = 0, y = 0;
    for (let i = 0; i < 24; i++) {
      const B = camera(i*15, e);
      for (const p of reaching(B)) { x = Math.max(x, Math.abs(dot(p, B[0]))); y = Math.max(y, Math.abs(dot(p, B[1]))); }
    }
    return [Math.min((W/2 - 34)/x, (H/2 - 16)/y), y];
  }
  function fit() {
    dpr = Math.min(window.devicePixelRatio || 1, 3); W = canvas.clientWidth; H = canvas.clientHeight;
    canvas.width = Math.round(W*dpr); canvas.height = Math.round(H*dpr);
    first = limits(D.view[1])[0]; fitted = null;
  }
  function lean() {                                    // smaller where a steeper view would leave the page
    if (fitted === elevation) return;
    const [most, y] = limits(elevation), B = camera(D.view[0], elevation); scale = Math.min(first, most); fitted = elevation;
    const across = reaching(B).map(p => dot(p, B[1])*scale), room = Math.max(0, H/2 - 16 - y*scale);
    up = Math.max(-room, Math.min(room, -(Math.min(...across) + Math.max(...across))/2));
  }

  // Strokes, in pixels of the page with y upwards, built anew for every view ------------
  const letters = [];
  function letter(i, text, x, y, seen = true) {
    while (letters.length <= i) letters.push(canvas.parentNode.appendChild(document.createElement("i")));
    const e = letters[i]; e.textContent = text; e.style.opacity = seen ? 1 : 0;
    e.style.transform = `translate(${W/2 + x}px,${H/2 - y}px) translate(-50%,-54%)`;
  }
  function strokes(B, alone) {
    // All edges of an empty space, those in sight, lines on bodies, thin marks, both again in grey for where the
    // space hides them, and symbols of one tone with the places of the white around their arrows.
    const ink = {far: [], space: [], bodies: [], thin: [], grey: [], symbols: [], halos: []}; let to = ink.space;
    const at = p => { const q = sub(p, middle); return [dot(q, B[0])*scale, dot(q, B[1])*scale + up, -dot(q, B[2])/reach]; };
    const facing = n => dot(n, B[2]) > 1e-4, onPage = n => unit([dot(n, B[0]), dot(n, B[1])]);
    const corner = (list, p, colour) => list.push(p[0]*2/W, p[1]*2/H, Math.min(.995, Math.max(-.995, p[2])), ...colour);
    const quad = (P, colour) => { for (const i of [0, 1, 2, 0, 2, 3]) {
      corner(to, P[i], colour); if (alone && (to == ink.bodies || to == ink.thin)) corner(ink.grey, P[i], colour == C.pen ? C.hidden : colour); } };
    const tone = p => alone && !open(p, B[2]) ? C.hidden : C.pen;
    function stroke(a, b, width, colour, lift = 0) {
      const x = b[0] - a[0], y = b[1] - a[1], l = Math.hypot(x, y) || 1, n = [-y/l*width/2, x/l*width/2];
      quad([[a[0] + n[0], a[1] + n[1], a[2] - lift], [b[0] + n[0], b[1] + n[1], b[2] - lift], [b[0] - n[0], b[1] - n[1], b[2] - lift], [a[0] - n[0], a[1] - n[1], a[2] - lift]], colour);
    }
    const chain = (P, width, colour, lift) => { for (let i = 0; i + 1 < P.length; i++) stroke(P[i], P[i + 1], width, colour, lift); };
    const closed = P => P.concat([P[0]]);
    const lengths = P => { const l = [0]; for (let i = 1; i < P.length; i++) l.push(l[i - 1] + Math.hypot(P[i][0] - P[i - 1][0], P[i][1] - P[i - 1][1])); return l; };
    function spot(P, l, t) {
      let i = 1; while (i < l.length - 1 && l[i] < t) i++;
      const f = Math.min(1, Math.max(0, (t - l[i - 1])/((l[i] - l[i - 1]) || 1)));
      return P[i - 1].map((x, j) => x + (P[i][j] - x)*f);
    }
    function dashes(P) {                               // black in sight, grey behind something
      const l = lengths(P), end = l[l.length - 1], count = Math.max(1, Math.round(end/7)); if (end < 3) return;
      for (let i = 0; i < count; i++) {
        const a = spot(P, l, (i + .22)/count*end), b = spot(P, l, (i + .78)/count*end);
        stroke(a, b, 1, C.hidden, 9); stroke(a, b, 1.25, C.pen, .003);
      }
    }
    function ring(x, y, radius, depth, colour) {
      const P = Array.from({length: 13}, (_, i) => [x + radius*Math.cos(i*Math.PI/6), y + radius*Math.sin(i*Math.PI/6), depth]);
      for (let i = 0; i < 12; i += 2) quad([[x, y, depth - .003], ...P.slice(i, i + 3).map(p => [p[0], p[1], depth - .003])], C.paper);
      chain(P, 1.1, colour, .004);
    }
    function walls(r, all) {                           // lines along a pulled figure at sharp corners and where its walls turn away
      const lines = [];
      for (let i = 0; i < r.curves.length; i += 2) {
        const [low, high] = [r.curves[i], r.curves[i + 1]], pull = sub(high[0], low[0]), count = low.length;
        const along = low.map((p, k) => unit(sub(low[(k + 1) % count], p))), seen = along.map(d => (dot(cross(d, pull), B[2]) > 0) != r.flip);
        low.forEach((p, k) => {
          const j = (k + count - 1) % count, sharp = dot(along[k], along[j]) < .82;
          if (all ? sharp : seen[k] != seen[j] || (sharp && seen[k])) lines.push([p, high[k]]);
        });
      }
      return lines;
    }
    // Edges of a region as chains: all, or those that it does not hide for sure.
    const edges = (r, all) => [...r.edges.filter(e => all || facing(e[2]) || facing(e[3])).map(e => e.slice(0, 2)),
      ...r.curves.map(closed), ...walls(r, all), ...r.creases].map(P => P.map(at));
    function stub(x, y, i, way = 1) {                  // one of the small axes: its end, the place of its letter, and whether it shows
      const u = B[0][i]*21*way, v = B[1][i]*21*way, l = Math.hypot(u, v), beyond = 1 + 8.5/(l || 1);
      return [x + u, y + v, x + u*beyond, y + v*beyond, l >= 7];
    }
    function axis(name, x, y, [u, v, ...place], i) { if (place[2]) stroke([x, y, -.99], [u, v, -.99], 1.1, C.axes); letter(i, name, ...place); }

    // The space, below everything else.
    if (alone) {
      to = ink.far; for (const P of edges(D.space, true)) chain(P, 1, C.far);
      to = ink.space; for (const P of edges(D.space)) chain(P, 1, C.space, .003);
    } else {
      if (D.boxed) for (const [a, b, m, n] of D.space.edges) if (facing(m) != facing(n)) stroke(at(a), at(b), 1, C.space, .003);
      for (const o of D.openings) if (facing(o.normal)) chain(closed(o.points.map(at)), 1, C.space, .012);
    }

    // Where the box cuts the design, and the edges of blocks.
    to = ink.bodies;
    if (now.tall == 1 && !alone) for (const cut of cuts[now.state]) chain(cut.points.map(at), 1.15, C.pen, dot(cut.normal, B[2]) < -1e-4 ? .001 : .004);
    for (const r of alone ? loaded.blocks.concat(loaded.reserved) : loaded.blocks) for (const P of edges(r)) chain(P, 1.15, C.pen, .004);

    // Outlines of loaded and held faces, and regions to leave empty.
    to = ink.thin; const held = D.supports.filter(s => s.loop).flatMap(s => [s.points, ...s.holes]);
    for (const path of D.loads.concat(D.turns).flatMap(l => l.outlines).concat(held)) chain(closed(path.map(at)), 1, C.pen, .004);
    for (const r of loaded.passages) {
      for (const [a, b] of r.edges) dashes([at(a), at(b)]);
      for (const curve of r.curves) dashes(closed(curve.map(at)));
      for (const line of walls(r)) dashes(line.map(at));
    }

    // Supports: a line beside the held face with hatching beyond it, and rollers between when it may slide.
    to = ink.symbols;
    let used = 3;
    function ground(P, out, rolls, colour) {
      const l = lengths(P), end = l[l.length - 1], gap = rolls ? 6.9 : 1.3; if (end < 5) return 0;
      chain(P.map((p, i) => [p[0] + out[i][0]*gap, p[1] + out[i][1]*gap, p[2]]), 2, colour, .002);
      const way = t => unit(spot(out, l, t));
      if (rolls) for (let i = 0, count = Math.max(2, Math.round(end/9)); i < count; i++) {
        const t = end*(i + .5)/count, p = spot(P, l, t), o = way(t); ring(p[0] + o[0]*3.4, p[1] + o[1]*3.4, 2.1, p[2], colour);
      }
      for (let i = 0, count = Math.max(2, Math.round(end/7.2)); i < count; i++) {
        const t = end*(i + .7)/count, p = spot(P, l, t), o = way(t), a = spot(P, l, Math.max(0, t - 1)), b = spot(P, l, Math.min(end, t + 1));
        const e = unit([b[0] - a[0], b[1] - a[1]]), x = [p[0] + o[0]*gap, p[1] + o[1]*gap, p[2]];
        stroke(x, [x[0] + (o[0] - e[0]*.8)*7, x[1] + (o[1] - e[1]*.8)*7, x[2]], 1.25, colour, .002);
      }
      return end;
    }
    function names(axes, places) {                     // held translations as small axes, pointing away, where all letters are on the page
      const marks = ([place, away]) => [...axes].map(name => {
        const i = "xyz".indexOf(name); return [name, ...place, stub(...place, i, B[0][i]*away[0] + B[1][i]*away[1] >= 0 ? 1 : -1)]; });
      const fits = spot => marks(spot).every(([, , , [, , x, y, seen]]) => !seen || (Math.abs(x) < W/2 - 7 && Math.abs(y) < H/2 - 7));
      for (const mark of marks(places.find(fits) || places[0])) axis(...mark, used++);
    }
    function support(s) {
      // Towards the ground, in a direction that shows on the page if there is one.
      const flat = w => Math.hypot(dot(w, B[0]), dot(w, B[1])), shown = s.ways.map(flat), most = Math.max(...shown);
      const way = s.ways[shown.findIndex(x => x > Math.min(.35, most - 1e-9))], ahead = flat(way) < .05, away = ahead ? [0, -1] : onPage(way);
      const rolls = s.axes != "xyz" && [...s.axes].some(name => Math.abs(way["xyz".indexOf(name)]) > .5);
      const beyond = .01*reach, sides = [], total = [0, 0];
      // In sight if a quarter of its ground is. Look just beyond the edge, where the ground is.
      const look = (p, out, length) => { total[1] += length; if (!alone || open(p.map((x, i) => x + out[i]*beyond), B[2])) total[0] += length; };
      if (!s.loop) {
        let P = s.points.map(at);
        for (let i = 0; i + 1 < s.points.length; i++) for (const t of [.1, .3, .5, .7, .9])
          look(s.points[i].map((x, j) => x + (s.points[i + 1][j] - x)*t), way, Math.hypot(...sub(s.points[i + 1], s.points[i])) + 1e-9);
        if (lengths(P).pop() < 5) P = [9, -9].map(t => [P[0][0] - away[1]*t, P[0][1] + away[0]*t, P[0][2]]);
        sides.push([P, P.map(() => away)]);
      } else {
        const p = s.points, count = p.length, next = i => (i + 1) % count;
        const along = p.map((a, i) => unit(sub(p[next(i)], a))), centre = [0, 1, 2].map(j => p.reduce((t, a) => t + a[j]/count, 0));
        let out = along.map(d => cross(d, way)); if (p.reduce((t, a, i) => t + dot(sub(a, centre), out[i]), 0) < 0) out = out.map(o => o.map(x => -x));
        // Beside these edges the ground shows, and all around straight ahead. It leaves those under a row of arrows if it can.
        let seen = out.map(o => ahead || facing(o) != facing(way)); const clear = seen.map((x, i) => x && !s.busy[i]);
        if (clear.some(x => x)) seen = clear;
        const first = Math.max(0, seen.findIndex(x => !x));
        for (let i = 0; i < count && seen.some(x => x);) {
          const j = (first + i) % count; if (!seen[j]) { i++; continue; }
          const run = [j];
          for (let k = next(j); i + run.length < count && seen[k] && dot(along[k], along[run[run.length - 1]]) > .8; k = next(k)) run.push(k);
          i += run.length;
          for (const k of run) look(p[k].map((x, j) => (x + p[next(k)][j])/2), out[k], Math.hypot(...sub(p[next(k)], p[k])));
          const P = run.concat([next(run[run.length - 1])]).map(k => at(p[k]));
          const normal = P.map((_, k) => { const a = P[Math.max(0, k - 1)], b = P[Math.min(P.length - 1, k + 1)], e = unit([b[0] - a[0], b[1] - a[1]]); return [-e[1], e[0]]; });
          const lead = ahead ? onPage(run.map(k => out[k]).reduce((a, b) => a.map((x, j) => x + b[j]))) : away;
          const flip = normal.reduce((t, o) => t + dot(o, lead), 0) < 0 ? -1 : 1;
          sides.push([P, normal.map(o => o.map(x => x*flip))]);
        }
      }
      let best = 0, places = [];
      for (const [P, out] of sides) {
        const length = ground(P, out, rolls, total[0] >= .25*total[1] ? C.pen : C.hidden); if (length <= best) continue;
        // Beside the middle of the ground, or beyond one of its ends.
        const o = unit(out.reduce((t, x) => [t[0] + x[0], t[1] + x[1]])), a = P[0], b = P[P.length - 1], on = unit([b[0] - a[0], b[1] - a[1]]);
        best = length; places = [[[(a[0] + b[0])/2 + o[0]*21, (a[1] + b[1])/2 + o[1]*21], away]];
        if (on[0] || on[1]) places.push([[a[0] - on[0]*21, a[1] - on[1]*21], on.map(x => -x)], [[b[0] + on[0]*21, b[1] + on[1]*21], on]);
      }
      if (s.axes != "xyz" && s.named && places.length) names(s.axes, places);
    }
    D.supports.forEach(support);
    for (const r of D.blocks) if (r.axes != "xyz") {
      const P = Array.from({length: 8}, (_, i) => at([0, 1, 2].map(j => r.ends[i >> j & 1][j]))), x = P.map(p => p[0]), y = P.map(p => p[1]);
      const middle = (Math.min(...y) + Math.max(...y))/2;
      names(r.axes, [[[Math.max(...x) + 9, middle], [1, 0]], [[Math.min(...x) - 9, middle], [-1, 0]]]);
    }

    // Torques. What is hidden of them is grey. The heads come after all other arrows, for nothing else says which way they
    // turn. A head is as deep as the plane of its arrow at its place on the page, so that a face below does not cut into it.
    // An arrow that leans is not where the page shows it. The space alone tells what hides it, also if there is a design.
    const white = draw => { const from = ink.symbols.length/6; draw(); ink.halos.push([from, ink.symbols.length/6]); };
    const heads = [...D.turns].sort((a, b) => dot(sub(a.centre, b.centre), B[2])).map(turn => {
      const [shown, real, across] = arc(turn, B), g = turn.size, n = B.map(b => dot(b, across));
      const leans = shown.some((p, i) => p.some((x, j) => Math.abs(x - real[i][j]) > 1e-9));
      const P = shown.map(at).map(p => leans ? [p[0], p[1], -.9] : p), l = lengths(P), end = l[l.length - 1], head = Math.min(11*g, .4*end);
      const last = P[P.length - 1], foot = spot(P, l, end - head), e = unit([last[0] - foot[0], last[1] - foot[1]]);
      const line = P.filter((_, i) => l[i] < end - .9*head).concat([spot(P, l, end - .9*head)]);
      // It lies on one side of its plane or on the other.
      const seen = p => [.01, -.01].some(aside => open(mix([1, p], [aside, across]), B[2]));
      const inks = real.slice(1).map((p, i) => !alone && !leans || seen(mix([.5, p], [.5, real[i]])) ? C.pen : C.hidden);
      const parts = line.slice(1).map((b, i) => [line[i], b, inks[i]]).filter(part => alone || part[2] == C.pen), tone = inks[inks.length - 2];
      if (!alone) chain(line, 2*g, C.hidden, 9);
      white(() => { for (const [a, b] of parts) stroke(a, b, 2*g + 2.2, C.paper, .008); });
      for (const [a, b, colour] of parts) stroke(a, b, 2*g, colour, .01);
      const tip = (grow, colour, lift) => {
        const corner = (ahead, aside) => {
          const x = e[0]*ahead - e[1]*aside, y = e[1]*ahead + e[0]*aside;
          return [last[0] + x, last[1] + y, last[2] + (leans ? 0 : (n[0]*x + n[1]*y)/n[2]/scale/reach) - lift];
        };
        const foot = -head - .9*grow, w = .4*head + 1.25*grow; quad([corner(1.4*grow, 0), corner(foot, w), corner(foot, 0), corner(foot, -w)], colour);
      };
      return () => {
        if (!alone) tip(0, C.hidden, 9);
        if (alone || tone == C.pen) { white(() => tip(1.1, C.paper, .008)); tip(0, tone, .01); }
      };
    });

    // Loads.
    for (const load of D.loads) {
      // An arrow is in sight if its middle is. Its end may lie between the steps of a slope.
      const g = load.size, middles = load.points.map((_, i) => { const [a, b] = tips(load, i, B); return a.map((x, j) => (x + b[j])/2); });
      const beside = [0, 1, 2].map(j => middles.reduce((t, m, i) => t + (m[j] - load.points[i][j])/middles.length, 0));
      const arrows = load.points.map((_, i) => {
        const [a, b] = tips(load, i, B).map(at), x = b[0] - a[0], y = b[1] - a[1], l = Math.hypot(x, y); if (l < 5) return null;
        const e = [x/l, y/l], head = Math.min(11*g, .55*l);
        const tip = (grow, colour, lift) => {
          const f = [b[0] - e[0]*(head + .9*grow), b[1] - e[1]*(head + .9*grow)], w = .4*head + 1.25*grow, z = b[2] - lift;
          quad([[b[0] + e[0]*1.4*grow, b[1] + e[1]*1.4*grow, z], [f[0] - e[1]*w, f[1] + e[0]*w, z], [...f, z], [f[0] + e[1]*w, f[1] - e[0]*w, z]], colour);
        };
        return {a, b: [b[0] - e[0]*head*.9, b[1] - e[1]*head*.9, b[2]], tip, colour: tone(middles[i])};
      }).filter(x => x);
      white(() => { for (const r of arrows) { stroke(r.a, r.b, 2*g + 2.2, C.paper, .008); r.tip(1.1, C.paper, .008); } });
      if (load.line) for (let i = 0; i + 1 < load.line.length; i++) {
        const [p, q] = [load.line[i], load.line[i + 1]]; stroke(at(p), at(q), 2.4, tone(p.map((x, j) => (x + q[j])/2 + beside[j])), .009);
      }
      for (const r of arrows) { stroke(r.a, r.b, 2*g, r.colour, .01); r.tip(0, r.colour, .01); }
    }
    for (const head of heads) head();

    // The axes, small, in the corner, with room for a letter on every side.
    const x = 37 - W/2, y = 37 - H/2; for (let i = 0; i < 3; i++) axis("xyz"[i], x, y, stub(x, y, i), i);
    for (let i = used; i < letters.length; i++) letters[i].style.opacity = 0;
    return ink;
  }

  // One picture -----------------------------------------------------------------------
  function draw() {
    if (!W || !ready()) return;
    lean();
    const w = canvas.width, h = canvas.height, sheet = G.canvas, B = camera(azimuth, elevation), S = G.body;
    if (sheet.width < w || sheet.height < h) { sheet.width = Math.max(sheet.width, w); sheet.height = Math.max(sheet.height, h); }
    gl.viewport(0, 0, w, h); gl.stencilMask(255); gl.clearColor(0, 0, 0, 0); gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT | gl.STENCIL_BUFFER_BIT);
    gl.enable(gl.DEPTH_TEST); gl.depthFunc(gl.LEQUAL);
    // The second bit of the stencil marks the lines of an empty space. The white around an arrow leaves them whole.
    function lines(ink, {mark = false, halos = []} = {}) {
      if (!ink.length) return;
      gl.disable(gl.CULL_FACE); G.flat.use(); gl.bindVertexArray(G.strip);
      gl.bindBuffer(gl.ARRAY_BUFFER, G.ink); gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(ink), gl.DYNAMIC_DRAW);
      gl.depthMask(false); gl.enable(gl.STENCIL_TEST); gl.stencilMask(mark ? 2 : 0); gl.stencilOp(gl.KEEP, gl.KEEP, gl.REPLACE);
      const part = (a, b, white) => { gl.stencilFunc(white ? gl.NOTEQUAL : gl.ALWAYS, 2, 2); if (b > a) gl.drawArrays(gl.TRIANGLES, a, b - a); };
      let from = 0; for (const [a, b] of halos) { part(from, a); part(a, b, true); from = b; }
      part(from, ink.length/6);
      gl.stencilMask(255); gl.disable(gl.STENCIL_TEST); gl.depthMask(true);
    }
    function put(mesh, kind, side, {grow = 0, pen = C.pen, tall = 1, lift = 0} = {}) {
      if (side) { gl.enable(gl.CULL_FACE); gl.cullFace(side); } else gl.disable(gl.CULL_FACE);
      S.use(); S.set("kind", "1i", kind); S.set("grow", "1f", grow); S.set("pen", "3fv", pen); S.set("tall", "1f", tall); S.set("lift", "1f", lift);
      gl.bindVertexArray(mesh.a); gl.drawElements(gl.TRIANGLES, mesh.count, mesh.type, 0);
    }
    function outline(mesh, kind, grow, passes, mark) { // alone, without the region inside it
      gl.enable(gl.STENCIL_TEST); gl.depthMask(false); gl.disable(gl.DEPTH_TEST); gl.colorMask(false, false, false, false);
      gl.stencilMask(1); gl.stencilFunc(gl.ALWAYS, 1, 1); gl.stencilOp(gl.KEEP, gl.KEEP, gl.REPLACE); put(mesh, 1, 0);
      gl.colorMask(true, true, true, true); gl.stencilMask(mark ? 2 : 0); gl.stencilFunc(gl.NOTEQUAL, 3, 1);
      for (const [pen, tested] of passes) { if (tested) gl.enable(gl.DEPTH_TEST); put(mesh, kind, gl.FRONT, {grow, pen}); }
      gl.stencilMask(1); gl.clear(gl.STENCIL_BUFFER_BIT); gl.stencilMask(255); gl.disable(gl.STENCIL_TEST); gl.enable(gl.DEPTH_TEST); gl.depthMask(true);
    }
    const design = (loaded.states[now.state] || {}).a ? loaded.states[now.state] : null;
    const depthOf = (mesh, lift = 0) => { gl.colorMask(false, false, false, false); put(mesh, 1, gl.BACK, {lift}); gl.colorMask(true, true, true, true); };
    if (dark) C.hidden = design ? [.82, .82, .82] : [.6, .6, .62];      // to stand out from the shade
    const ink = strokes(B, !design);
    S.use();
    S.set("B", "Matrix3fv", true, B.flat()); S.set("middle", "3fv", middle); S.set("size", "3fv", D.box); S.set("reach", "1f", reach);
    S.set("V", "4f", scale*2/W, scale*2/H, 0, up*2/H); S.set("px", "2f", 2/W, 2/H); S.set("dpr", "1f", dpr); S.set("cell", "1f", scale*dpr);
    S.set("paper", "3fv", C.paper); S.set("dz", "1f", D.step); S.set("lit", "1f", now.lit); S.set("night", "1f", dark ? 1 : 0);
    const bodies = (pen, lift) => {                    // blocks win where they share a face with the design, held ones over kept ones
      const block = (r, kind) => {
        const m = sub(r.middle, middle); S.use(); S.set("centre", "2f", W/2 + dot(m, B[0])*scale, H/2 + dot(m, B[1])*scale + up);
        put(r, 1, gl.FRONT, {grow: .92, lift, pen}); put(r, kind, gl.BACK, {lift: kind == 3 ? .0025 : .0015, pen});
      };
      loaded.blocks.forEach(r => block(r, 3)); if (!design) loaded.reserved.forEach(r => block(r, 2));
    };
    const forget = () => gl.clear(gl.DEPTH_BUFFER_BIT);
    if (design) {
      if (D.openings.length) depthOf(loaded.space);    // the space hides its own holes on the far side
      lines(ink.space); forget(); if (!D.boxed) outline(loaded.space, 1, 1.2, [[C.space, false]]);
      put(design, 1, gl.FRONT, {grow: 1.55, tall: now.tall, lift: -.004}); put(design, 0, gl.BACK, {tall: now.tall});
      bodies(C.pen, -.004);
    } else {                                           // first what the space hides, in grey, and then what is in sight
      lines(ink.far, {mark: true}); bodies(C.hidden, -.004); lines(ink.grey); forget();
      depthOf(loaded.space); lines(ink.space, {mark: true});
      if (!D.space.edges.length && !D.space.curves.length) outline(loaded.space, 1, 1.2, [[C.space, false]], true);
      bodies(C.pen, .004);
    }
    for (const r of loaded.passages) if (r.a) outline(r, 4, 1.25, [[C.hidden, false], [C.pen, true]]);
    lines(ink.bodies); lines(ink.thin);
    if (!design) { forget(); loaded.blocks.concat(loaded.reserved).forEach(r => depthOf(r, .0015)); }
    lines(ink.symbols, {halos: ink.halos}); gl.bindVertexArray(null);
    page.clearRect(0, 0, w, h); page.drawImage(sheet, 0, sheet.height - h, w, h, 0, 0, w, h);
  }

  // The pointer -----------------------------------------------------------------------
  let asked = false, grab = null, turning = 0;
  const again = () => { if (!asked) { asked = true; requestAnimationFrame(() => { asked = false; draw(); }); } };
  canvas.addEventListener("pointerdown", e => { grab = [e.clientX, e.clientY, azimuth, elevation]; canvas.setPointerCapture(e.pointerId); cancelAnimationFrame(turning); });
  canvas.addEventListener("pointermove", e => {
    if (!grab) return;
    azimuth = grab[2] - (e.clientX - grab[0])*.45; elevation = Math.max(-89, Math.min(89, grab[3] + (e.clientY - grab[1])*.35)); again();
  });
  for (const name of ["pointerup", "pointercancel"]) canvas.addEventListener(name, () => { grab = null; });
  const ease = t => t*t*(3 - 2*t);
  canvas.addEventListener("dblclick", () => {          // back to the first view
    const a = azimuth, e = elevation, turn = ((D.view[0] - a) % 360 + 540) % 360 - 180, t0 = performance.now();
    (function step(t) {
      const k = ease(Math.min(1, Math.max(0, (t - t0)/520))); azimuth = a + turn*k; elevation = e + (D.view[1] - e)*k; again();
      if (k < 1) turning = requestAnimationFrame(step);
    })(t0);
  });

  // The run again: conditions, the space fills, the updates, then the shade rises --------
  const count = root.querySelector(".count"), rest = count.textContent, last = D.states.length - 1, T = [.8, 1.5, 4.6, 5.8];
  let playing = 0;
  function moment(t) {
    if (t < T[0]) now = {state: -1, lit: -1, tall: 1};
    else if (t < T[1]) now = {state: 0, lit: -1, tall: Math.max(.02, ease((t - T[0])/(T[1] - T[0])))};
    else if (t < T[2]) now = {state: Math.min(last - 1, Math.floor((t - T[1])/(T[2] - T[1])*last)), lit: -1, tall: 1};
    else now = {state: last, lit: t >= T[3] ? 1e9 : Math.ceil((t - T[2])/(T[3] - T[2])*D.box[2]/D.step)*D.step, tall: 1};
    if (t >= T[3]) say(); else count.textContent = t < T[1] ? "\u00a0" : "update " + D.states[now.state].name;
    draw();
  }
  function play() {
    cancelAnimationFrame(playing); const t0 = performance.now();
    (function step(t) { moment((t - t0)/1000); if ((t - t0)/1000 < T[3]) playing = requestAnimationFrame(step); })(t0);
  }
  function say() {                                     // the button appears only where it works
    count.textContent = rest; if (last < 1) return;
    const button = document.createElement("button"); button.type = "button"; button.textContent = "replay"; button.onclick = play;
    count.append(", ", button);
  }

  if (!ready()) return;                                // the still picture stays
  root.querySelector("img").remove(); canvas.style.height = D.height + "px"; canvas.style.width = "100%";
  root.pytopo3d = {moment, turn: (a, e) => { azimuth = a; elevation = e; draw(); }};
  new ResizeObserver(() => { if (canvas.isConnected) { fit(); draw(); } else release(); }).observe(canvas);
  say(); fit(); draw();
}
