// WebGPU adapter + compute benchmark in Playwright's full Chromium (not the headless shell, which always falls back to SwiftShader).
import { createServer } from 'node:http';
import { writeFileSync } from 'node:fs';
import { chromium } from 'playwright';
const html = `<!doctype html><canvas id=c width=256 height=256></canvas><script>
window.run = async () => {
  if (!navigator.gpu) return { err: 'no navigator.gpu' };
  const a = await navigator.gpu.requestAdapter(); if (!a) return { err: 'no adapter' };
  const info = { vendor: a.info?.vendor, arch: a.info?.architecture, desc: a.info?.description, fallback: a.info?.isFallbackAdapter ?? a.isFallbackAdapter };
  const d = await a.requestDevice();
  const N = 1 << 22;
  const code = \`@group(0) @binding(0) var<storage, read_write> b: array<f32>;
  @compute @workgroup_size(256) fn main(@builtin(global_invocation_id) g: vec3u) {
    let i = g.x; if (i >= arrayLength(&b)) { return; }
    var x = b[i]; for (var k = 0u; k < 64u; k++) { x = x * 0.999 + sin(x) * 0.001; } b[i] = x; }\`;
  const p = d.createComputePipeline({ layout: 'auto', compute: { module: d.createShaderModule({ code }), entryPoint: 'main' } });
  const buf = d.createBuffer({ size: N * 4, usage: GPUBufferUsage.STORAGE });
  const bg = d.createBindGroup({ layout: p.getBindGroupLayout(0), entries: [{ binding: 0, resource: { buffer: buf } }] });
  const pass = async (n) => { const e = d.createCommandEncoder(); for (let j=0;j<n;j++){ const c = e.beginComputePass(); c.setPipeline(p); c.setBindGroup(0, bg); c.dispatchWorkgroups(N/256); c.end(); } d.queue.submit([e.finish()]); await d.queue.onSubmittedWorkDone(); };
  await pass(1); const t = performance.now(); await pass(10); const ms = (performance.now() - t) / 10;
  return { info, msPerDispatch: +ms.toFixed(2) };
};</script>`;
const server = createServer((q, r) => { r.setHeader('content-type', 'text/html'); r.end(html); }).listen(0);
const url = `http://localhost:${server.address().port}/`;
const out = {};
for (const [name, args] of Object.entries({ default: ['--enable-unsafe-webgpu'], 'forced-swiftshader': ['--enable-unsafe-webgpu', '--use-webgpu-adapter=swiftshader'] })) {
  try {
    const b = await chromium.launch({ channel: 'chromium', headless: true, args });
    const p = await b.newPage(); await p.goto(url);
    out[name] = await Promise.race([p.evaluate(() => window.run()), new Promise((_, j) => setTimeout(() => j(new Error('timeout')), 180000))]);
    await b.close();
  } catch (e) { out[name] = { err: String(e.message).split('\n')[0] }; }
}
server.close();
console.log(JSON.stringify(out, null, 1));
writeFileSync(process.argv[2] ?? 'webgpu.json', JSON.stringify(out, null, 1));
