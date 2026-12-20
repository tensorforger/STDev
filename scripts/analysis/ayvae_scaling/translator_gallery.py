"""Compare matched benchmark crops and scores across compact RGB translators."""

import argparse
import json

from stdev.paths import ANALYSIS_OUTPUTS_DIRECTORY
from stdev.pipelines.ayvae.pretrain.selection import FOCUS
from stdev.pipelines.ayvae.rgb_source import SOURCES

MODELS = [
    "Wan 2.1",
    "MiniMax-H3-Image",
    "SDXL",
    "FLUX.1",
    "SD 1.5",
    "SD 3.5",
    "KVAE 3.0 2D",
    "dinac3_96",
]
LABELS = {
    "native": "Native",
    "multi_ema_4_0": "EMA · 4 · zero",
    "multi_ema_4_0.5": "EMA · 4 · half",
    "multi_ema_4_1": "EMA · 4 · unit",
    "multi_raw_4_0": "Raw · 4 · zero",
    "multi_ema_2_0": "EMA · 2 · zero",
    "multi_raw_2_0": "Raw · 2 · zero",
    "multi_ema_1_0": "EMA · 1 · zero",
}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--release", action="store_true")
    release = parser.parse_args().release
    root = ANALYSIS_OUTPUTS_DIRECTORY
    results = {}
    models = dict(zip(SOURCES, MODELS, strict=True))
    labels = LABELS
    if release:
        models = {"qwen": "Qwen Image 2.1", "ming": "Ming 0.2", **models, "production": "FLUX.2"}
        labels = {
            "native": "Native",
            "base4_high": "Base 4 · High",
            "rf1_high": "RF 1 · High",
            "rf1_medium": "RF 1 · Medium",
            "base4_medium": "Base 4 · Medium",
        }
    for source, name in models.items():
        base = root / f"ayvae_{source}_v1"
        native = root / "ayvae_flux_v1/flux" if source == "production" else base / "native"
        path = root / "ayvae_release" / source if release else base
        if not release and not (path / "summary.json").exists():
            continue
        scores = {}
        for label in labels:
            folder = native if label == "native" else path / label
            scores[label] = json.loads((folder / "scores.json").read_text())
            for i in FOCUS:
                assert (folder / f"{i:04d}.png").stat().st_size > 0
        results[name] = dict(
            path=str(path.relative_to(root)), native=str(native.relative_to(root)), scores=scores
        )
    assert results
    page = """<!doctype html><html lang="en"><meta charset="utf-8">
    <meta name="viewport" content="width=device-width, initial-scale=1">
    <title>AyVAE · Axis comparisons</title>
    <style>
    body{font:16px system-ui;background:#15191e;color:#eee;margin:2em auto;width:96%;max-width:1336px}
    h1{font-size:1.6em}p,small{color:#aac1ce}select{border:1px solid #526069;border-radius:6px;padding:8px;
    background:#202b32;color:white;font:inherit;max-width:100%}
    table{font-variant-numeric:tabular-nums;border-collapse:collapse}
    td,th{text-align:right;padding:4px 14px}td:first-child,th:first-child{text-align:left}
    tr:hover{background:#222e36}b{color:#82eed5}
    header,section{display:grid;grid-template-columns:repeat(5,minmax(0,1fr));gap:5px}
    header{position:sticky;top:0;background:#15191e;padding:12px 0;align-items:center}
    img{width:100%;display:block}h3{font-size:.95rem;font-weight:500}
    </style><h1>AyVAE · Axis v1 · 1,000 images</h1>
    <p>Choose the source VAE and compare its native decoder with the translated outputs. Each label gives weights, calls and initial noise scale. All translated rows use null HFF.</p>
    <table><thead><tr><th>Decoder</th><th>Patch FID ↓</th><th>FID ↓</th><th>PSNR ↑</th></tr></thead><tbody></tbody></table>
    <p>256 px crops from 1024 px reconstructions. The first column shows the reference.</p>
    <header><select id="model" aria-label="Source VAE"></select></header><main></main>
    <script>
    const results=RESULTS, labels=LABELS, focus=FOCUS;
    const model=document.querySelector('#model');
    Object.keys(results).forEach(m=>model.add(new Option(m,m)));
    const choices=Array.from({length:4},(_,i)=>{
      const s=document.createElement('select');
      s.ariaLabel='Decoder '+(i+1);
      Object.entries(labels).forEach(([k,v])=>s.add(new Option(v,k)));
      s.selectedIndex=i;
      document.querySelector('header').append(s);
      return s;
    });
    function render(){
      const {path,native,scores}=results[model.value];
      const best=['patch_fid','fid','psnr'].map((k,i)=>(i===2?Math.max:Math.min)(...Object.keys(labels).map(l=>scores[l][k])));
      document.querySelector('tbody').innerHTML=Object.entries(labels).map(([k,v])=>{
        const row=scores[k];
        return '<tr><td>'+v+'</td>'+[row.patch_fid,row.fid,row.psnr].map((x,i)=>'<td>'+(x===best[i]?'<b>'+x.toFixed(4)+'</b>':x.toFixed(4))+'</td>').join('')+'</tr>';
      }).join('');
      document.querySelector('main').innerHTML=Object.entries(focus).map(([id,[title]])=>{
        const file=id.padStart(4,'0')+'.png';
        return '<h3>'+id+' · '+title.replaceAll('_',' ')+'</h3><section>'+['ayvae_ming_v1/truth',...choices.map(s=>s.value==='native'?native:path+'/'+s.value)].map(folder=>'<a href="'+folder+'/'+file+'"><img loading="lazy" alt="'+title+'" src="'+folder+'/'+file+'"></a>').join('')+'</section>';
      }).join('');
    }
    document.querySelectorAll('select').forEach(s=>s.onchange=render);
    render();
    </script></html>"""
    for i in FOCUS:
        assert (root / "ayvae_ming_v1" / "truth" / f"{i:04d}.png").is_file()
    if release:
        page = page.replace(
            "Each label gives weights, calls and initial noise scale.",
            "EMA weights, four-step base and one-step distilled. RGB noise 1 and alpha noise 0.",
        )
    (root / ("ayvae_release.html" if release else "ayvae_translators.html")).write_text(
        page.replace("RESULTS", json.dumps(results))
        .replace("LABELS", json.dumps(labels))
        .replace("FOCUS", json.dumps(FOCUS))
    )


if __name__ == "__main__":
    main()
