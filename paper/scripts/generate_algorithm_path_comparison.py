"""Replay one median-gain benchmark scene and export comparable path panels."""
from pathlib import Path
import sys, json, ast, argparse
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / '3D'))
OUT = ROOT / 'paper/figures/generated/algorithm_path_comparison'
DATA = ROOT / '3D/benchmark_results/paper_final_2026/algorithm_path_comparison'
BASE = ROOT / '3D/benchmark_results/stage2_new_comparisons'
LABELS = {
 'rrt':'RRT', 'rrt_connect':'RRT-Connect', 'rrt_star':'RRT*',
 'heuristic_bidirectional_rrt_star':'启发式双向 RRT*', 'rrt_sharp':'RRT#',
 'vfrrt':'Energy-Goal VFRRT', 'wind_cone_rrt_star':'Wind-Cone-RRT*',
 'nrrt_star_3d':'NRRT*-3D', 'rrtformer_3d':'RRT*former-3D', 'cnn_rrt_star':'CNN-RRT*'}

def replay():
 import benchmark_planner_suite_3d as suite
 import torch
 from scipy.ndimage import distance_transform_edt
 torch.set_num_threads(1)
 source = pd.read_csv(BASE / 'stage2_combined_main_runs.csv')
 ok = source[source.success.astype(str).str.lower().eq('true')]
 means = ok.pivot_table(index='scenario', columns='planner', values='energy', aggfunc='mean')
 gains = (100*(means.rrt_star-means.cnn_rrt_star)/means.rrt_star).sort_values()
 assert len(gains)==270 and gains.notna().all(), 'All 270 scenes must be retained'
 scenario = gains.index[round(.5*(len(gains)-1))]
 rows = source[source.scenario.eq(scenario)]
 first = rows.iloc[0]
 start, goal = ast.literal_eval(first.start), ast.literal_eval(first.goal)
 geometry = ROOT / '3D/fluent_batch' / ('geometry_'+first['map'].split('_')[1]) / (first['map']+'.json')
 wind = ROOT / '3D/fluent_batch/wind_fields' / (first.wind+'.npy')
 map_ = suite.build_map(json.loads(geometry.read_text())['buildings'], wind)
 clearance = distance_transform_edt(map_.type_map.data == suite.TYPES.FREE)
 args = suite.parse_args([])
 for filename in ['stage2_main_rerun_metadata.json','stage2_final_cnn_rerun_metadata.json']:
  values = json.loads((BASE/filename).read_text())['arguments']
  for key,value in values.items():
   if key not in {'planners','reference'}: setattr(args,key,value)
 args.sample_steps, args.stop_policy, args.save_paths = 3000, 'first', True
 DATA.mkdir(parents=True,exist_ok=True)
 cache = DATA/'runs.csv'
 records = pd.read_csv(cache).to_dict('records') if cache.exists() else []
 metadata = dict(scenario=scenario, map=first['map'],wind=first.wind,start=start,goal=goal,
  selection='Nearest ordered median of scene-mean CNN energy reduction versus standard RRT* across all 270 scenes',
  selection_gain_percent=float(gains.loc[scenario]), scene_count=len(gains),
  path_selection='Successful run nearest the within-planner median energy; three recorded seeds',
  protocol='first feasible solution, maximum 3000 iterations, fixed 5 m extension',
  geometry=str(geometry), wind_file=str(wind), arguments=vars(args))
 (DATA/'metadata.json').write_text(json.dumps(metadata,ensure_ascii=False,indent=2),encoding='utf-8')
 for name in LABELS:
  for run in rows[rows.planner.eq('cnn_rrt_star')].sort_values('run').itertuples():
   if any(r['planner']==name and r['seed']==run.seed for r in records): continue
   print('Running',name,'seed',run.seed,flush=True)
   record = suite.run_planner(name,lambda: suite.make_planner(name,map_,start,goal,args,run_seed=int(run.seed)),map_,clearance,int(run.run),int(run.seed),True,True)
   record.update(scenario=scenario,map=first['map'],wind=first.wind,start=str(start),goal=str(goal))
   records.append(record)
   pd.DataFrame(records).to_csv(cache,index=False)
   print('  success=',record['success'],'E=',record.get('energy'),'L=',record.get('length'),flush=True)

def draw(compact_only=False, language='zh'):
 import matplotlib
 matplotlib.use('Agg')
 import matplotlib.pyplot as plt
 from matplotlib.lines import Line2D
 if language not in {'zh', 'en'}:
  raise ValueError('language must be zh or en')
 output = OUT / 'en' if language == 'en' else OUT
 labels = dict(LABELS)
 if language == 'en':
  labels['heuristic_bidirectional_rrt_star'] = 'Heuristic Bi-RRT*'
 plt.rcParams.update({'font.family':'sans-serif','font.sans-serif':['Arial','Microsoft YaHei'],
  'font.size':9,'pdf.fonttype':42,'svg.fonttype':'none','axes.unicode_minus':False})
 meta=json.loads((DATA/'metadata.json').read_text(encoding='utf-8'))
 runs=pd.read_csv(DATA/'runs.csv')
 selected=[]
 for name in LABELS:
  g=runs[runs.planner.eq(name)&runs.success.astype(str).str.lower().eq('true')]
  if g.empty: raise ValueError('No successful path: '+name)
  row=g.loc[(g.energy-g.energy.median()).abs().idxmin()]
  path=np.asarray(json.loads(row.path_json),float)
  assert np.allclose(path[0],meta['start']) and np.allclose(path[-1],meta['goal'])
  assert np.isclose(np.linalg.norm(np.diff(path,axis=0),axis=1).sum(),row.length)
  selected.append(row)
 output.mkdir(parents=True,exist_ok=True)
 if language == 'zh':
  pd.DataFrame(selected).to_csv(DATA/'selected_paths.csv',index=False)
 buildings=json.loads(Path(meta['geometry']).read_text())['buildings']
 def panel(ax,row,i):
  ax.set_facecolor('none')
  for b in buildings:
   dx,dy,dz=[float(b[k]) for k in ('width','depth','height')]
   ax.bar3d(float(b['x'])-155-dx/2,float(b['z'])-155-dy/2,0,dx,dy,dz,
    color='#CBD5E1',edgecolor='#94A3B8',linewidth=.22,alpha=.23,shade=True)
  path=np.asarray(json.loads(row.path_json),float)
  color='#D99000' if row.planner=='cnn_rrt_star' else '#2A7080'
  ax.plot(*path.T,color=color,linewidth=2.2,zorder=15)
  ax.scatter(*meta['start'],color='#2F6B9A',s=28,marker='o',depthshade=False,zorder=20)
  ax.scatter(*meta['goal'],color='#C44E52',s=54,marker='*',depthshade=False,zorder=20)
  ax.set(xlim=(0,100),ylim=(0,100),zlim=(0,100),xlabel='x (m)',ylabel='y (m)',zlabel='z (m)')
  ax.set_box_aspect((1,1,1)); ax.view_init(elev=25,azim=-58)
  for a in (ax.xaxis,ax.yaxis,ax.zaxis):
   a.set_ticks([0,50,100]); a.pane.set_facecolor((.97,.98,.99,1))
   a._axinfo['grid'].update(color='#D9DEE4',linewidth=.5)
  ax.tick_params(labelsize=7,pad=0)
  ax.set_title(f'({chr(97+i)}) {labels[row.planner]}',fontsize=11,fontweight='bold',pad=20,fontfamily='Arial' if language == 'en' else 'Microsoft YaHei')
  ax.text2D(.5,1.015,f'L = {row.length:.1f} m    E = {row.energy:.1f} J',transform=ax.transAxes,
   ha='center',fontsize=9,color='#334155')
 def save(fig,stem,dpi=600):
  fig.savefig(output/(stem+'.pdf'),facecolor='white')
  fig.savefig(output/(stem+'.svg'),facecolor='white')
  fig.savefig(output/(stem+'.png'),dpi=dpi,facecolor='white')
  plt.close(fig)
 for i,row in ([] if compact_only else enumerate(selected)):
  fig=plt.figure(figsize=(4.1,4.0)); ax=fig.add_subplot(111,projection='3d')
  panel(ax,row,i); fig.subplots_adjust(left=.02,right=.9,bottom=.08,top=.82)
  save(fig,f'{i+1:02d}_{row.planner}',600)
 for nr,nc,stem in ([(2,5,'comparison_2x5')] if compact_only else [(2,5,'comparison_2x5'),(1,10,'comparison_1x10')]):
  fig=plt.figure(figsize=(15.0,7.6) if nr==2 else (4.0*nc,4.0*nr+.4))
  for i,row in enumerate(selected): panel(fig.add_subplot(nr,nc,i+1,projection='3d'),row,i)
  fig.subplots_adjust(left=.005,right=.975,bottom=.09 if nr==2 else .065,top=.91,
   wspace=-.08 if nr==2 else .12,hspace=.40 if nr==2 else .25)
  fig.legend(handles=[Line2D([],[],color='#2F6B9A',marker='o',linestyle='',label='Start'),
   Line2D([],[],color='#C44E52',marker='*',linestyle='',label='Goal')],
   loc='lower center',ncol=2,frameon=False,bbox_to_anchor=(.5,0))
  save(fig,stem)
 if language == 'zh':
  (output/'caption-zh.txt').write_text('同一测试场景下的首次可行路径对比。场景按 CNN-RRT* 相对标准 RRT* 的场景平均节能率中位点选择；各算法显示三次成功重复中能耗最接近中位数的路径，L 和 E 分别表示所示路径长度与模型能耗。半透明方柱为建筑，蓝色圆点和红色星号为起点和终点。各面板采用相同坐标范围与视角。该图展示单场景路径形态，总体性能见统计表。',encoding='utf-8')
 print(pd.DataFrame(selected)[['planner','seed','energy','length']].to_string(index=False),flush=True)

if __name__=='__main__':
 parser=argparse.ArgumentParser(); parser.add_argument('--draw-only',action='store_true'); args=parser.parse_args()
 if not args.draw_only: replay()
 draw()
