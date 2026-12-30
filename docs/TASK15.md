# 15 个 LIBERO-X 任务（Q-planning 数据采集）

每类 5 个。策略 `pi05-liberox-base`，每次执行 8 步，20 Hz，单步满足目标即成功，成功后 2 秒停止。

在「控制台」点击「创建仿真」，勾选「Task15 采集预设」。任务列表只显示下表中的任务。若当前任务不在列表内，系统会选中第一个可用任务。

切换任务时，界面从 [task15_collection.yaml](../configs/task15_collection.yaml) 载入策略、执行步数、该任务的最长步数和成功后自动停止选项。初始状态重置为 0，种子在 100–109 内时保留，其他情况设为 100。开始前可以手动修改，种子和初始状态需要自行轮换。取消勾选会恢复启用预设前的任务和参数。

- **base 成功率**：筛选时 30 局，seed 50–59，不用于训练和评测。
- **最长步数**：筛选和平台预览里最慢的成功局 + 200 步，向上取整到 50。例外：第 11 个沿用之前的 950；第 15 个按 500 步筛选时的最慢成功局（472 步）定为 700，之后在 700 步下最慢的成功局是 689 步。
- **初始状态**：10 个都用。seed 0–9 和 100–109 下都没有开局碰撞（每个任务 200 个组合）；用其他 seed 之前要重新检查。
- **seed**：0–9 只用于评测；100–109 用于正式采集。
- **接近奇异点**：30 局里雅可比最小奇异值低于 0.02 的局数。
- **贴着关节极限**：30 局里超过 10% 的步数离关节极限不到 0.05 rad 的局数。

| # | 类别 | 级别 | 场景 | 指令 | base 成功率 | 最长步数 | 接近奇异点 | 贴着关节极限 |
|---|---|---|---|---|---|---|---|---|
| 1 | Switch | L1 | SCENE44 | open the microwave | 21/30 | 750 | 1 | 2 |
| 2 | Switch | L1 | SCENE36 | turn off the flat stove | 21/30 | 600 | 1 | 0 |
| 3 | Switch | L1 | SCENE36 | open the middle drawer of the wooden cabinet | 21/30 | 550 | 0 | 0 |
| 4 | Switch | L1 | SCENE45 | close the top and middle drawer of the white cabinet | 19/30 | 1050 | 5 | 2 |
| 5 | Switch | L3 | SCENE1 | open the middle drawer of the wooden cabinet | 16/30 | 900 | 8 | 2 |
| 6 | Combined | L1 | SCENE45 | close the top drawer of the white cabinet and place the bowl in the middle drawer | 24/30 | 950 | 1 | 0 |
| 7 | Combined | L1 | SCENE5 | place the green bowl in the bottom drawer of the white cabinet and close the drawer | 23/30 | 1050 | 6 | 3 |
| 8 | Combined | L1 | SCENE40 | place the moka pot on the stove and turn off the stove | 16/30 | 1000 | 0 | 0 |
| 9 | Combined | L3 | SCENE45 | place the bowl in the top drawer and close the top drawer | 16/30 | 700 | 7 | 0 |
| 10 | Combined | L1 | SCENE11 | place the green bowl on the flat stove and turn on the flat stove | 25/30 | 1050 | 0 | 0 |
| 11 | Pick-and-Place | L1 | SCENE24 | place the green bowl onto the plate that is in the table center and place the black bowl onto the plate that is next to the blue bowl | 20/30 | 950 | 30 | 9 |
| 12 | Pick-and-Place | L1 | SCENE31 | place the largest bowl in the left side of the drainer and the medium bowl in the right side | 16/30 | 1200 | 1 | 0 |
| 13 | Pick-and-Place | L2 | SCENE41 | place the moka pot in the basket | 22/30 | 650 | 0 | 0 |
| 14 | Pick-and-Place | L3 | SCENE30 | place the frypan on top of the wooden shelf | 19/30 | 650 | 5 | 0 |
| 15 | Pick-and-Place | L2 | SCENE10 | place the wine bottle to the left of the bowl drainer | 13/30 | 700 | 0 | 0 |

第 15 个的成功判定偶尔会误判：13 局成功里有 1 局，瓶子只是被碰到沥水架旁边，没有放进去。统计时要看瓶子最后的高度：放好约 0.929 m，误判那局是 0.899 m。

第 15 个的初始位置不是官方原版：LIBERO-X 官方文件里，0 号和 9 号的酒瓶一开始就是倒的。这里换成了酒瓶立着的版本，文件是 `configs/tasks/init/LEVEL2/EXTENSION_KITCHEN_SCENE10_place_the_wine_bottle_to_the_left_of_the_bowl_drainer.init`。

- 只改了 0 号和 9 号的酒瓶（姿态和位置），碗、盘子和 1–8 号都没变。
- 新位置在任务规定的范围内随机抽取，在 seed 0–9 和 100–109 下检查过：酒瓶不倒、不滑，也没有一开始就满足目标。
- 所有方法都要用这份文件，成绩不能和用官方初始位置跑出的结果直接比。按任务名直接读官方文件的脚本（`scripts/eval_pickplace_direct.py`、`vla_rynn_iql/evaluation.py`）不会用到它，不要用它们测第 15 个。
- 上表第 15 个的 13/30 是用官方初始位置筛选的结果。

任务 ID：

1. `LEVEL1::EXTENSION_KITCHEN_SCENE44_open_the_microwave`
2. `LEVEL1::EXTENSION_KITCHEN_SCENE36_turn_off_the_flat_stove`
3. `LEVEL1::EXTENSION_KITCHEN_SCENE36_open_the_middle_drawer_of_the_wooden_cabinet`
4. `LEVEL1::EXTENSION_KITCHEN_SCENE45_close_the_top_and_middle_drawer_of_the_white_cabinet`
5. `LEVEL3::EXTENSION_KITCHEN_SCENE1_LEVEL3__T8_open_the_middle_drawer_of_the_wooden_cabinet`
6. `LEVEL1::EXTENSION_KITCHEN_SCENE45_close_the_top_drawer_of_the_white_cabinet_and_place_the_bowl_in_the_middle_drawer`
7. `LEVEL1::EXTENSION_KITCHEN_SCENE5_place_the_green_bowl_in_the_bottom_drawer_of_the_white_cabinet_and_close_the_drawer`
8. `LEVEL1::EXTENSION_KITCHEN_SCENE40_place_the_moka_pot_on_the_stove_and_turn_off_the_stove`
9. `LEVEL3::EXTENSION_KITCHEN_SCENE45_LEVEL3__T256_place_the_bowl_in_the_top_drawer_and_close_the_top_drawer`
10. `LEVEL1::EXTENSION_KITCHEN_SCENE11_place_the_green_bowl_on_the_flat_stove_and_turn_on_the_flat_stove`
11. `LEVEL1::EXTENSION_KITCHEN_SCENE24_green_bowl_onto_plate_that_is_table_center_and_black_bowl_onto_plate_that_is_next_blue_bowl`
12. `LEVEL1::EXTENSION_KITCHEN_SCENE31_largest_bowl_left_side_drainer_and_medium_bowl_right_side`
13. `LEVEL2::EXTENSION_KITCHEN_SCENE41_place_the_moka_pot_in_the_basket`
14. `LEVEL3::EXTENSION_KITCHEN_SCENE30_LEVEL3__T170_place_the_frypan_on_top_of_the_wooden_shelf`
15. `LEVEL2::EXTENSION_KITCHEN_SCENE10_place_the_wine_bottle_to_the_left_of_the_bowl_drainer`
