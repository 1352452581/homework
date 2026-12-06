from pathlib import Path
import json, statistics, csv
root=Path('/home/wangzishuo/My_project')
folder=root/'G1_台阶成功率测试_20261206'
d=json.loads((folder/'raw_results.json').read_text())
rows=d['rows']; assert len(rows)==d['stair_envs'];assert len({r['env_id'] for r in rows})==len(rows)
groups={mode:[r for r in rows if r['mode']==mode] for mode in ('sampled','mean')}
labels={'sampled':'采样动作（接近训练）','mean':'均值动作（对照）'}
def pct(a,b):return f'{100*a/b:.1f}%' if b else '无样本'
def frac(a,b):return f'{a}/{b}（{pct(a,b)}）'
def interval(values):return f'{min(values):.2f}～{max(values):.2f}' if values else '无样本'
def count(g,key):return sum(bool(r[key]) for r in g)
def trow(cells):return '| '+' | '.join(map(str,cells))+' |\n'
text='# G1台阶成功率卡点测试表（2026-12-06）\n\n'
text+='本测试仅推理和记录，不修改训练源码、奖励、阈值、原检查点或模型权重。观察器只在进程内读取原成功判定的中间结果，并逐步断言分解条件与原判定完全相同。\n\n'
text+='**结论：本次模型能跨阶并到达末端；采样动作下主要卡在“双脚同时有效承重”与“总角速度足够小”，两者共同打断连续0.5秒站稳。均值动作组仍有一半回合未成功，其剩余瓶颈主要集中在双脚平台承重条件。**\n\n'
text+='## 测试条件\n\n' 
text+='| 项目 | 本次设置 |\n| --- | --- |\n'
for cells in [('模型',d['checkpoint']),('仿真','Isaac Sim / PhysX，原Unitree-G1-29dof-Velocity混合任务'),('台阶','A阶段第0级，单级上阶，5～5.5cm'),('目标速度与初始朝向','0.7m/s；面向或背向台阶，各±45°'),('环境/样本',f"{d['num_envs']}个混合环境，其中{d['stair_envs']}个台阶环境；每个台阶环境只计第一个完整回合"),('分组','按环境编号交替采样动作/均值动作；两组均保留观测噪声'),('推扰','台阶无推扰；普通地形保留检查点原设置，不计入本表'),('时长','每个台阶回合成功、失败或40秒超时才结束；未完成回合不计作失败'),('控制周期',f"{d['dt']:.2f}秒"),('模型std均值',f"{d['policy_std_mean']:.4f}"),('随机种子',d['seed'])]:text+=trow(cells)
text+='\n## 完整回合结果\n\n| 指标 | 采样动作 | 均值动作 |\n| --- | --- | --- |\n'
for name,f in [('完整回合数',lambda g:str(len(g))),('成功',lambda g:frac(count(g,'success'),len(g))),('跌倒或越界等失败',lambda g:frac(count(g,'failure'),len(g))),('未成功且未失败，最终超时',lambda g:frac(sum(r['timeout'] and not r['success'] and not r['failure'] for r in g),len(g))),('曾跨过第一阶边缘',lambda g:frac(sum(r['first_cross_seconds']>=0 for r in g),len(g))),('曾到达末端目标',lambda g:frac(sum(r['first_arrive_seconds']>=0 for r in g),len(g))),('第一阶到达时间（秒）',lambda g:interval([r['first_cross_seconds'] for r in g if r['first_cross_seconds']>=0])),('末端到达时间（秒）',lambda g:interval([r['first_arrive_seconds'] for r in g if r['first_arrive_seconds']>=0])),('起点距第一阶（米）',lambda g:interval([r['distance_to_first_edge_m'] for r in g])),('所有条件最长同时连续满足（秒）',lambda g:interval([r['max_all_conditions_hold_seconds'] for r in g]))]:text+=trow([name,*[f(groups[m]) for m in groups]])
text+='\n“失败”与“没成功”含义不同。一直不摔倒但没有连续站稳，也会在40秒超时；这种回合降低成功率，却不增加失败率。成功回合不再重复计为超时失败。\n\n'
text+='## 到达末端后，具体卡在哪个条件\n\n'
text+='下面百分比的分母为“已经到过末端目标之后、直到该回合结束”的环境步数，不是回合成功率。达到目标后即使漂出安全区，这些时间也保留在分母中。\n\n'
text+='| 成功条件 | 实际门槛 | 采样动作满足比例 | 均值动作满足比例 |\n| --- | --- | --- | --- |\n'
conditions=[('all_risers','每一级有脚承重接触','当前单级已记录有效接触'),('goal_contacts','双脚在末端高度承重','两脚力均≥30N、接触点有效、接触高度各距平台<2cm'),('landed','身体与双脚都在平台安全区','已到目标；机身距末阶0.3～1.7m，脚位于0.1～1.9m'),('linear_quiet','机身平面速度足够小','XY合速度<0.15m/s'),('angular_quiet','机身总角速度足够小','XYZ角速度向量模长<0.4rad/s，不只是yaw'),('upright','身体足够直立','重力投影对应倾斜小于约20°'),('within_lane','没有横向漂离通道','相对出生中心线横向距离<0.6m'),('standing_height','机身高度合格','相对末端平台0.6～1.0m')]
for key,name,threshold in conditions:
 rates=[]
 for mode,g in groups.items():
  numerator=sum(r['gates'][key]['post_arrival_pass_steps'] for r in g);den=sum(r['post_arrival_steps'] for r in g)
  rates.append(pct(numerator,den))
 text+=trow([name,threshold,*rates])
for key,name in [('post_arrival_both_loaded_steps','补充：双脚均承重且接触点有效'),('post_arrival_contact_height_ok_steps','补充：两脚接触高度都匹配平台')]:
 rates=[pct(sum(r[key] for r in g),sum(r['post_arrival_steps'] for r in g)) for g in groups.values()]
 text+=trow([name,'用于拆解上面的“双脚平台承重”条件',*rates])
text+='\n注意：同时满足的概率不是各行百分比相乘；各条件相关，且生产代码还要求它们不间断地同时满足0.5秒。\n\n'
text+='## 单个门槛是否足以解释全部卡点\n\n'
text+='在原有轨迹上，仅计算“假设忽略某一个条件，其他条件是否曾连续满足0.5秒”。这只是影子计数，不改变动作、物理或课程，也不是实际降低阈值后的仿真成功率。\n\n'
text+='| 假设暂时忽略的条件 | 采样动作可达标回合 | 均值动作可达标回合 |\n| --- | --- | --- |\n'
for key,name,threshold in conditions:
 vals=[frac(sum(r['gates'][key]['counterfactual_success_without_gate'] for r in g),len(g)) for g in groups.values()]
 text+=trow([name,*vals])
text+='\n该计数包括原本已经成功的回合；须与“原始成功数”比较，才是增加的可达标回合数。若去掉单个条件仍无法达标，说明多个条件共同限制，不能只归咎于其中一项。\n\n'
text+='## 到达后的实际运动幅度\n\n| 量 | 采样动作中位数 / P90 | 均值动作中位数 / P90 |\n| --- | --- | --- |\n'
for key,label in [('post_arrival_planar_speed','XY合速度（m/s），门槛<0.15'),('post_arrival_total_angular_speed','总角速度（rad/s），门槛<0.4')]:
 vals=[f"{d[m][key]['p50']:.3f} / {d[m][key]['p90']:.3f}" if d[m][key] else '无样本' for m in groups]
 text+=trow([label,*vals])
text+='\n## 面向和背向分组\n\n| 动作方式 | 初始朝向 | 完整回合 | 成功 | 曾到达末端 |\n| --- | --- | --- | --- | --- |\n'
for mode,g in groups.items():
 for facing,label in [('front','面向台阶'),('back','背向台阶')]:
  part=[r for r in g if r['facing']==facing]
  text+=trow([labels[mode],label,len(part),frac(count(part,'success'),len(part)),frac(sum(r['first_arrive_seconds']>=0 for r in part),len(part))])
text+='\n## 每回合明细\n\n| 环境 | 动作方式 | 朝向偏角（度，世界yaw） | 完成类型 | 跨第一阶（秒） | 到末端（秒） | 最长全条件稳定（秒） |\n| --- | --- | --- | --- | --- | --- | --- |\n'
for r in rows:
 end='成功' if r['success'] else '失败' if r['failure'] else '超时未成功'
 text+=trow([r['env_id'],'采样' if r['mode']=='sampled' else '均值',f"{r['initial_yaw_degrees']:.1f}",end,f"{r['first_cross_seconds']:.2f}" if r['first_cross_seconds']>=0 else '未到',f"{r['first_arrive_seconds']:.2f}" if r['first_arrive_seconds']>=0 else '未到',f"{r['max_all_conditions_hold_seconds']:.2f}"])
text+='\n## 适用边界\n\n'
text+='- 一个模型、一个随机种子、A阶段上台阶；不能替代所有等级、下阶或实物通行率测评。\n- 两种动作方式使用不同环境、不同初始朝向和后续轨迹，不是严格同初始状态的配对因果实验。\n- 本次是专门观察成功条件的测试；“总角速度<0.4”与课程的“整回合yaw误差≤0.35”是两套不同门槛，后者没有参与单回合成功定义。\n- 观测在成功清零之前采集，完整回合只计一次，没有将残留成功标志或未完成回合重复累计。\n- 检查点环境数量256、本次128，所以使用相同地形布局的新初始分配并固定A阶段，不能声称恢复了原训练中的每个物理状态。\n\n'
text+='## 判断与后续检查方向\n\n'
text+='| 问题 | 本次判定 |\n| --- | --- |\n'
text+=trow(['是否根本走不到台阶/末端','不是：36/36回合均到达。'])
text+=trow(['是否主要因为摔倒','不是：本次没有跌倒或越界失败，未成功回合全部超时。'])
text+=trow(['采样动作为什么成功率为0','到达后总角速度门槛满足时间仅6.2%，双脚平台有效承重仅8.9%；全部条件最长连续满足仅0.02～0.04秒。'])
text+=trow(['只降低一个门槛是否就够','在本次采样轨迹中不是；影子计数显示单独去掉任一条件仍无回合达到其余条件连续0.5秒。'])
text+=trow(['均值动作还有什么瓶颈','实际9/18成功；仅影子忽略双脚平台承重时18/18轨迹可达标，提示接触/承重连续性是主要剩余限制。'])
text+=trow(['是否已证明接触传感器错误','没有；这里承重条件还要求接触点有效，需进一步区分真实单脚卸载、持续踏步和接触数据缺失。不能仅凭表格宣称传感器错误。'])
text+=trow(['下一步优先级','先检查动作探索下的站立晃动及双脚接触/承重连续性；不建议仅缩短起点距离或直接删除双脚承重要求。'])
text+='\n本次没有自动修改上述门槛或训练参数。原始逐回合数据与复测脚本位于同目录下的 `G1_台阶成功率测试_20261206/`。\n' 
report=root/'G1_台阶成功率卡点测试表_2026-12-06.md'
report.write_text(text)
print(report)
for mode,g in groups.items():
 print(mode,len(g),'success',count(g,'success'),'failed',count(g,'failure'),'arrived',sum(r['first_arrive_seconds']>=0 for r in g),'maxhold',interval([r['max_all_conditions_hold_seconds'] for r in g]))
 for key,name,_ in conditions:
  den=sum(r['post_arrival_steps'] for r in g)
  print(name,pct(sum(r['gates'][key]['post_arrival_pass_steps'] for r in g),den),'without',sum(r['gates'][key]['counterfactual_success_without_gate'] for r in g))
