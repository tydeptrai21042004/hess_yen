"""Basic per-experiment summary and publication-friendly PDF figures."""
from pathlib import Path
import pandas as pd
import numpy as np
from framework.storage import atomic_csv

def report(folder):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    for f in sorted(folder.glob('*.csv')):
        if f.stem.endswith('_summary_auto'):continue
        try:d=pd.read_csv(f)
        except pd.errors.EmptyDataError:continue
        if d.empty:continue
        numeric=[c for c in ('psnr','ssim','nc','asr','raw_ber','decoded_ber','exact','extract_ms','embed_ms','metadata_npz_bytes','signed_margin','acceptance_rate','angle_error','local_mse_max','embed_ms_median','extract_ms_median','entropy','gradient_mean','nc_attack','asr_attack','nc_R','nc_G','nc_B','watermark_psnr','watermark_ssim','delta_e00') if c in d and pd.api.types.is_numeric_dtype(d[c]) and d[c].notna().any()]
        groups=[c for c in ('method','n','payload_rgb_size','attack','setting','parameter','value','scenario','search_step','error_count') if c in d]
        if not numeric:continue
        if groups:
            summary=d.groupby(groups,dropna=False)[numeric].mean().reset_index()
        else:summary=pd.DataFrame([d[numeric].mean()])
        atomic_csv(folder/(f.stem+'_summary_auto.csv'),summary)
        write_latex(folder/'tables'/f'{f.stem}_summary.tex',summary)
        # Separate plots; do not imply missing ASR is zero.
        for x in ('method','setting','error_count','search_step','scenario','n','attack','host'):
            if x not in d or d[x].nunique()<2:continue
            for y in numeric[:4]:
                s=d.groupby(x)[y].mean().dropna()
                if s.empty:continue
                fig,ax=plt.subplots(figsize=(7,3.6));s.plot(kind='bar',ax=ax);ax.set_ylabel(y);ax.set_xlabel(x);fig.tight_layout();stem=folder/'figures'/f'{f.stem}_{x}_{y}';stem.parent.mkdir(exist_ok=True);fig.savefig(stem.with_suffix('.pdf'));fig.savefig(stem.with_suffix('.png'),dpi=160);plt.close(fig)
            break


def write_latex(path, frame):
    """Portable booktabs table; no Jinja dependency."""
    def esc(value):
        if pd.isna(value):return '--'
        if isinstance(value,(float,np.floating)):return f'{value:.5g}'
        replacements={'\\':r'\textbackslash{}','_':r'\_','%':r'\%','&':r'\&','#':r'\#','$':r'\$','{':r'\{','}':r'\}','~':r'\textasciitilde{}','^':r'\textasciicircum{}'}
        return ''.join(replacements.get(c,c) for c in str(value))
    path.parent.mkdir(parents=True,exist_ok=True)
    # Wide/raw summaries remain in CSV; tables contain the same data, without fabricated values.
    lines=[r'\begin{tabular}{'+'l'*len(frame.columns)+'}',r'\toprule',' & '.join(map(esc,frame.columns))+r' \\',r'\midrule']
    lines+=[' & '.join(map(esc,row))+r' \\' for row in frame.itertuples(index=False,name=None)]
    lines += [r'\bottomrule',r'\end{tabular}']
    path.write_text('\n'.join(lines)+'\n')
