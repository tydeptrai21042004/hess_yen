EXPERIMENTS={
'E01':'main','E02':'ablation','E03':'capacity','E04':'sensitivity','E05':'pareto',
'E06':'mathematical','E07':'security','E08':'complexity','E09':'statistics',
'E10':'synchronization','E11':'ecc','E12':'carrier_selection','E13':'combined_attacks',
'E14':'image_characteristics','E15':'local_distortion','E16':'authentication_margin',
'E17':'metadata_overhead','E18':'key_sensitivity','E19':'failure_analysis','E20':'visual_comparison','E21':'color_watermark','E22':'spatial_cropping'}
DEPENDENCIES={'E02':['E01'],'E03':['E06'],'E08':['E01'],'E09':['E01'],'E14':['E01'],'E18':['E07']}

def resolve(ids):
    ordered=[]
    def visit(e):
        if e not in EXPERIMENTS:raise ValueError(f'Unknown experiment {e}')
        for d in DEPENDENCIES.get(e,[]):visit(d)
        if e not in ordered:ordered.append(e)
    for e in ids:visit(e)
    return ordered
