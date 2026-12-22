# 15 个 LIBERO-X 任务（Q-planning 数据采集）

每类 5 个。策略 `pi05-liberox-base`，每次执行 8 步，20 Hz，单步满足目标即成功，成功后 2 秒停止。

- **base 成功率**：筛选时 30 局，seed 50–59，不用于训练和评测。
- **最长步数**：最慢的成功局 + 200 步，向上取整到 50；第 11 个沿用之前的 950。
- **不用的初始状态**：在部分 seed 下开局会碰撞（检查了 seed 0–9 和 100–109）。
- **seed**：0–9 只用于评测；100–109 用于正式采集。

| # | 类别 | 级别 | 场景 | 指令 | base 成功率 | 最长步数 | 不用的初始状态 |
|---|---|---|---|---|---|---|---|
| 1 | Switch | L1 | SCENE44 | open the microwave | 21/30 | 750 | 无 |
| 2 | Switch | L1 | SCENE36 | turn off the flat stove | 21/30 | 600 | 无 |
| 3 | Switch | L1 | SCENE1 | open the top drawer of the wooden cabinet | 24/30 | 900 | 无 |
| 4 | Switch | L1 | SCENE45 | close the top and middle drawer of the white cabinet | 19/30 | 1050 | 无 |
| 5 | Switch | L2 | SCENE1 | open the middle drawer of the wooden cabinet | 20/30 | 950 | 6 |
| 6 | Combined | L1 | SCENE45 | close the top drawer of the white cabinet and place the bowl in the middle drawer | 24/30 | 950 | 无 |
| 7 | Combined | L1 | SCENE46 | place the wine bottle from the drawer onto the top layer of the wine rack and close the drawer | 12/30 | 1300 | 无 |
| 8 | Combined | L2 | SCENE40 | place the moka pot on the stove and turn off the stove | 17/30 | 1050 | 1 |
| 9 | Combined | L3 | SCENE45 | place the bowl in the top drawer and close the top drawer | 16/30 | 700 | 无 |
| 10 | Combined | L1 | SCENE11 | place the green bowl on the flat stove and turn on the flat stove | 25/30 | 1050 | 无 |
| 11 | Pick-and-Place | L1 | SCENE24 | place the green bowl onto the plate that is in the table center and place the black bowl onto the plate that is next to the blue bowl | 20/30 | 950 | 无 |
| 12 | Pick-and-Place | L1 | SCENE31 | place the largest bowl in the left side of the drainer and the medium bowl in the right side | 16/30 | 1200 | 无 |
| 13 | Pick-and-Place | L2 | SCENE41 | place the moka pot in the basket | 22/30 | 650 | 无 |
| 14 | Pick-and-Place | L3 | SCENE30 | place the frypan on top of the wooden shelf | 19/30 | 650 | 无 |
| 15 | Pick-and-Place | L1 | SCENE10（书房） | place the left striped book into the left desk caddy's right compartment and place the right striped book into the left desk caddy's right compartment and place the orange book into the left desk caddy's left compartment | 13/30 | 1450 | 无 |

任务 ID：

1. `LEVEL1::EXTENSION_KITCHEN_SCENE44_open_the_microwave`
2. `LEVEL1::EXTENSION_KITCHEN_SCENE36_turn_off_the_flat_stove`
3. `LEVEL1::EXTENSION_KITCHEN_SCENE1_open_the_top_drawer_of_the_wooden_cabinet`
4. `LEVEL1::EXTENSION_KITCHEN_SCENE45_close_the_top_and_middle_drawer_of_the_white_cabinet`
5. `LEVEL2::EXTENSION_KITCHEN_SCENE1_open_the_middle_drawer_of_the_wooden_cabinet`
6. `LEVEL1::EXTENSION_KITCHEN_SCENE45_close_the_top_drawer_of_the_white_cabinet_and_place_the_bowl_in_the_middle_drawer`
7. `LEVEL1::EXTENSION_KITCHEN_SCENE46_wine_bottle_from_drawer_onto_top_layer_wine_rack_and_close_drawer`
8. `LEVEL2::EXTENSION_KITCHEN_SCENE40_place_the_moka_pot_on_the_stove_and_turn_off_the_stove`
9. `LEVEL3::EXTENSION_KITCHEN_SCENE45_LEVEL3__T256_place_the_bowl_in_the_top_drawer_and_close_the_top_drawer`
10. `LEVEL1::EXTENSION_KITCHEN_SCENE11_place_the_green_bowl_on_the_flat_stove_and_turn_on_the_flat_stove`
11. `LEVEL1::EXTENSION_KITCHEN_SCENE24_green_bowl_onto_plate_that_is_table_center_and_black_bowl_onto_plate_that_is_next_blue_bowl`
12. `LEVEL1::EXTENSION_KITCHEN_SCENE31_largest_bowl_left_side_drainer_and_medium_bowl_right_side`
13. `LEVEL2::EXTENSION_KITCHEN_SCENE41_place_the_moka_pot_in_the_basket`
14. `LEVEL3::EXTENSION_KITCHEN_SCENE30_LEVEL3__T170_place_the_frypan_on_top_of_the_wooden_shelf`
15. `LEVEL1::EXTENSION_STUDY_SCENE10_left_striped_book_left_caddy_right_and_right_striped_book_left_caddy_right_and_orange_book_left_caddy_left`
