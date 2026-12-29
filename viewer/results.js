function mean(values, key) {
  return values.reduce((sum, item) => sum + item[key], 0) / values.length;
}

export function table(head, body) {
  return `<div class="table-wrap"><table><thead><tr>${head.map(h => `<th>${h}</th>`).join('')}</tr>
    </thead><tbody>${body.map(row => `<tr>${row.map(cell => `<td>${cell}</td>`).join('')}</tr>`).join('')}
    </tbody></table></div>`;
}

function score(scene, run, index) {
  const value = index === undefined ? run.psnr : run.frames[index].psnr;
  return `<a href="#${scene.id}/${run.variant}/comparison/${index ?? 0}">${value.toFixed(2)}</a>`;
}

export function delta(n) {
  return `<b class="${n < 0 ? 'negative' : 'positive'}">${n > 0 ? '+' : ''}${n.toFixed(2)}</b>`;
}

export function results(scenes, study) {
  const paired = scenes.filter(s => s.cases.length === 3);
  const extra = scenes.filter(s => s.cases.length === 2);
  const all = scenes.flatMap(s => s.cases);
  const meshes = all.filter(c => c.variant !== 'extrapolate');
  const groups = [
    ['短跨度 6 帧', paired.map(s => s.cases[0])],
    ['长跨度 6 帧', paired.map(s => s.cases[1])],
    ['长跨度 12 帧', paired.map(s => s.cases[2])],
    ['范围内（配对）', extra.map(s => s.cases[0])],
    ['范围外（配对）', extra.map(s => s.cases[1])],
    ['全部基准', all.filter(c => c.variant === 'base')],
  ];
  const aggregate = groups.map(([name, runs]) => [
    name, runs.length, mean(runs, 'psnr').toFixed(2), mean(runs, 'ssim').toFixed(4),
    mean(runs, 'lpips').toFixed(4), `${(100 * mean(runs, 'coverage')).toFixed(2)}%`,
    mean(runs, 'rotation').toFixed(2) + '°', Math.round(mean(runs, 'faces')).toLocaleString('zh-CN'),
    mean(runs, 'time').toFixed(2) + ' s',
  ]);
  const rows = paired.map(s => {
    const [short, wide, dense] = s.cases;
    return [study ? `<a href="#ablation/${s.id}">${s.name}</a>` : s.name, wide.span, wide.turn.toFixed(1) + '°', score(s, short), score(s, wide),
      score(s, dense), delta(wide.psnr - short.psnr), delta(dense.psnr - wide.psnr)];
  });
  const beyond = extra.map(s => {
    const [base, ext] = s.cases;
    return [s.name, score(s, base), ...ext.frames.map((_, i) => score(s, ext, i)),
      score(s, ext), delta(ext.psnr - base.psnr)];
  });
  const decreased = paired.filter(s => s.cases[0].psnr > s.cases[1].psnr).length;
  const improved = paired.filter(s => s.cases[1].psnr < s.cases[2].psnr).length;
  const unshared = meshes.filter(m => m.boundary === 1).length;
  return `<article><h1>实验对比</h1>
    <p>RealEstate10K · ${scenes.length} 个场景 · ${all.length} 组评估 · ${meshes.length} 份网格</p>
    <h2>各组均值</h2>
    ${table(['实验条件', '场景数', 'PSNR (dB)', 'SSIM', 'LPIPS', '命中率', '旋转误差', '三角面', '编码耗时'], aggregate)}
    <p>各组按场景等权平均。PSNR 和 SSIM 越高越好，LPIPS 越低越好。计时为 CPU 单次前向。范围外组沿用对应基准网格。</p>
    <h2>相同测试帧，改变取景跨度</h2>
    <p>拉大跨度后，${decreased} 个场景的 PSNR 下降。保留长跨度的 6 个原视角并补到 12 帧后，${improved} 个场景改善。表中分数与差值单位为 dB。</p>
    ${study ? '<p><a href="#ablation">6 → 12 帧消融实验</a> · <a href="#zpressor">ZPressor 同帧对照</a></p>' : ''}
    ${table(['场景', '长跨度（帧）', '最大转角', '短 6', '长 6', '长 12', '扩大跨度', '增加输入'], rows)}
    <p>每个条件共用同一组 3 个测试帧。航拍片段末尾变暗，仅保留前 240 帧。视频跨度与可见内容、遮挡和重叠程度相关，无法折算为实际场地大小。</p>
    <h2>相同网格，视角移出输入范围</h2>
    <p>近、中、远分别取剩余视频段的 10%、50% 和 100% 位置。范围内外使用不同的真实帧，分数与差值单位为 dB。</p>
    ${table(['场景', '范围内均值', '近', '中', '远', '范围外均值', '变化'], beyond)}
    <h2>表面连接性</h2>
    <p>${meshes.length} 个后处理网格中有 ${unshared} 个网格的所有边都只属于一个三角形。即使投影视图覆盖率高，这些面片也没有形成按索引连接的封闭表面。当前测试未验证物理碰撞或绝对尺度。</p>
    <p><a href="https://arxiv.org/abs/2605.26115" target="_blank" rel="noopener">TriSplat 论文</a>
    · <a href="https://acceptodds.com/papers/iclr2027-1075" target="_blank" rel="noopener">ICLR 2027 审稿讨论（第三方镜像）</a></p>
    </article>`;
}
