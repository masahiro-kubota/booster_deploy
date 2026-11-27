# k1_pikachu_react：react の動きを K1 で 1 回流す

react（T215、旧作業名 pika_street_cute。k10 の手本、715 コマ、50 Hz、14.3 秒）の体の動きを、学習した BeyondMimic の方策で K1 に 1 回流す task。
T215 の流れ（agent-system `docs/inbox/T215/motion-package/flow.html`）の ⑧（体だけ、`react --only body`）と ⑨（体と顔を同時、`react`）のための口である。

**K1 では一度も動かしていない。** 値の根拠と、K1 で確かめていないこと（[K1 で最初に確かめること](#k1-で最初に確かめること)）を下に書く。

## ファイル

| ファイル | 中身 |
| --- | --- |
| `__init__.py` | task の登録。失敗しても stderr に出すだけで、ほかの task は登録されたまま残る（下の「ほかの task を壊さない作り」） |
| `lib/react.py` | 方策（`ReactPolicy`、BeyondMimicPolicy に首の目標の切り詰め・傾きの停止・開始の合図を足したもの）と設定（`K1PikachuReactControllerCfg`） |
| `lib/start_signal.py` | 開始の合図。`PIKA_START_SIGNAL` があるときだけ、方策の最初の 1 歩で UDP を 1 つ送る |
| `data/k1_pikachu_react_k10_model_5999.pt` | 方策（TorchScript、913 KB、sha256 `7cd43dcb00a93675…`）。booster_train `logs/rsl_rl/k1_pikachu_react_k10_head_v1sim_headori/2026-11-26_15-54-23_t215_k10_6000/exported/` の react の名前の書き出し。T215 が MuJoCo で動かした t215 の名前の書き出し（sha256 `b69961f8…`）と重みは同じ（state_dict の 12 個がすべて一致、masa-ubuntu で確認） |
| `data/k1_pikachu_react_k10_model_5999.manifest.json` | 学習の `params/env.yaml` の行動の倍率と首の切り詰め。BeyondMimicPolicy が起動時に、deploy の倍率（0.25 × トルク上限 ÷ kp）と比べて、違えば `[WARN]` を出す |
| `data/k1_pikachu_react_k10.npz` | 動き（964 KB、sha256 `440092dd1781be44…`）。booster_assets `motions/K1/k1_pikachu_react_k10.npz`。学習の `motion_file` の `k1_pikachu_t215_k10.npz` は、これへのシンボリックリンク |
| `data/K1_22dof_react.xml` | MuJoCo のモデル。booster_assets の `K1_22dof.xml` に、学習と同じ頭の質量（head r27 の combined、4.62 kg）、ロータの慣性（armature）、トルク上限を入れたもの。T215 の sim2sim が実行時に入れていた値をファイルにした |

方策と動きは、既存の Pikachu の task と同じく git に入れた（合わせて約 1.9 MB。`pikachu_idle_shuffle/data/` と同じ置き方。K1 は pull したものだけを動かすので、ここに要る）。

## 使い方

### MuJoCo（PC、masa-ubuntu）

```bash
cd booster_deploy
# 手本の最初のコマから（T215 の sim2sim と同じ始め方）。--compare で T215 の結果と 1 歩ずつ比べる
CUDA_VISIBLE_DEVICES= python scripts/check_react_mujoco.py --start ref --ref-csv <k1_pikachu_react_k10_50fps.csv> \
    --compare <T215 runs/run_nodelay.csv> --output-dir <出力先>
# K1 の手順のとおり：吊って X、下ろして立たせ、A。動きのあと 10 秒、最後のコマを保つ
CUDA_VISIBLE_DEVICES= python scripts/check_react_mujoco.py --start crane --hold 2 --extra-s 10 --output-dir <出力先>
# 画面で見る
python scripts/deploy.py --task k1_pikachu_react --mujoco
```

### K1（⑧ 体だけ）

手順は booster_experiments の README「実機テストの手順：待機とすり足の方策」の `shuffle` と同じで、task だけを `react` にする。**PREP（L2 と Start）は使わない。**

1. K1 を吊り、DAMP のまま電源を入れる。`launch_deploy.sh update`、`check-runtime`（最後の行が `k1_pikachu_react: task, TorchScript and motion loaded` であること）。
2. `bash $T/launch_deploy.sh launch react "$RUN_DIR/trials/react-0"`
3. 吊ったまま X（長押し）。脚と腕が 1 秒で固定姿勢（react の最初のコマ。脚は Idle の最初の姿勢と同じ）になる。10 秒、右足首の振動、膝・首の垂れを見る。
4. クレーンを下ろし、関節を固定したまま手で立たせる。ロープが 3 cm たるむまで。
5. A。react を 14.3 秒流し、そのあとは最後のコマ（最初のコマと同じ姿勢）を追い続ける。
6. 終わったら、クレーンでたるみを 2〜3 cm に詰めてから L2 + Back（DAMP）。deploy は X を待つ段階に戻る。

### K1（⑨ 体と顔を同時）

顔を `pikachu_pi_k1.sh face-start hardware:=dynamixel` と `pika-cmd face engage` で ENGAGED にしておく（pikachu-pi の README「react の顔を K1 で流す」）。確認の端末で watcher を先に起動し、deploy の端末では `PIKA_START_SIGNAL` を付けて起動する。

```bash
python3 $T/react_face_on_start.py --clip react --count 1 --log "$RUN_DIR/trials/react-face-0/face-start.jsonl"  # 確認の端末
PIKA_START_SIGNAL=udp://127.0.0.1:47615 bash $T/launch_deploy.sh launch react "$RUN_DIR/trials/react-face-0"     # deploy の端末
```

A を押すと、方策の最初の 1 歩で deploy が UDP を 1 つ送り、watcher が `pika-cmd play react --in 1 --end` を打つ。**顔は体より遅れて始まる**（pika_cmd の起動と `--in` の分。見積もりで 3.5〜5.5 秒、K1 で未測定）。遅れは watcher のログの `face_lag_ms` に毎回残る。体と顔を同じ時刻に始める形は、/home/masa/work-react-real/K-start-signal.md の「同期の形」に案を書いた（未実装）。

## 決めた値と根拠

関節の順は K1 の実機の順（`K1_CFG.joint_names`）。方策の入出力は Isaac の順（`K1_CFG.sim_joint_names`）で、動きの npz の `joint_names` がこの順と一致することを試験で確かめている。

| 項目 | 値 | 根拠 | idle（`k1_pikachu_idle_shuffle`・`k1_idle_real_kd100`）との違いと理由 |
| --- | --- | --- | --- |
| 脚・腕の kp・kd | 股ピッチ 30.20 / 3.605、股ロール 21.45 / 2.560、股ヨー 17.85 / 2.130、膝 60.40 / 4.807、足首 35.69 / 4.260、腕 3.948 / 0.2513 | 学習の env.yaml `scene.robot.actuators`（固有振動数 4 Hz、減衰比 1.5 などから出した値） | idle_shuffle と同じ。`k1_idle_real_kd100` は足首の kd だけを 2.130 にしている（2026-09-25 の自作 idle の実験値。Booster の README の式でモーター側の kd を出したもの。project-memos `k1-ankle-closed-link-kd.md`）。react は、より新しく K1 で方策を動かした idle_shuffle（2026-10-18 shuffle-0、約 68 秒）に合わせ、学習の 4.260 のままにした。どちらが K1 の足首に合うかは分かっていない（**未確認**） |
| 首の kp・kd | 30 / 3 | env.yaml の head（HeadV1Sim） | idle_shuffle と同じ（頭 v1 の首）。`k1_idle_real_kd100` は 3.948 / 0.2513（別の学習の首） |
| トルク上限 | 首 6、腕 14、股 68 / 76 / 38.3、膝 112、足首 38.3 N·m | env.yaml `effort_limit_sim` | idle_shuffle と同じ。K1 には送らない（deploy が送るのは目標角・kp・kd だけ）。行動の倍率 0.25 × 上限 ÷ kp と、MuJoCo のトルクの切り詰めにだけ使う |
| 行動の基準（default_joint_pos） | 肩ロール左 −1.3・右 1.3、ほかは 0 | env.yaml `init_state.joint_pos`（`use_default_offset: true`） | `k1_idle_real_kd100` と同じ。idle_shuffle は Idle の最初のコマ（その学習の基準） |
| 首の目標の切り詰め | ヨー ±1.0297、ピッチ −0.2967〜0.7505 | env.yaml `actions.joint_pos.clip`。ファームウェアの首の範囲（robot_config.yaml）と同じ | idle_shuffle と同じ。`k1_idle_real_kd100` は切り詰めないが、ファームウェアが首の指令を切る |
| 傾きの停止 | 胴体 0.7 rad（40°） | idle_shuffle の `TILT_STOP_RAD` | idle_shuffle と同じ。BeyondMimicPolicy 自身の止め（動きの向きから 60°）も残る。react の動きの胴体の傾きは 3.7〜7.0° |
| 動きの繰り返し | しない（1 回） | react は 1 回の反応の動き | 動きの終わりのあとは、最後のコマ（最初のコマと同じ）を追い続ける。学習ではこの状態を見ていない（**未確認**。MuJoCo では 10 秒立った） |
| 固定姿勢（X） | react の最初のコマ。右足首ロールだけ 0.28 | idle_shuffle と同じ理由（2026-10-17 に可動域の端 0.344 の右足首が 26 Hz で振動） | 最初のコマの脚は Idle の最初のコマと同じ（右足首ロールは 0.345 と 0.344）。肘ピッチは最初から −1.80（idle_shuffle が −2.22 から変えた値と同じ） |
| 固定姿勢のゲイン | 足首 kp 150・kd 5、ほかは K1 の prepare のゲイン（首 40 / 1.5 など） | idle_shuffle と同じ | 同じ |
| 開始の合図 | `PIKA_START_SIGNAL` が無ければ何もしない | ⑨ のため | idle には無い |

## 範囲（動き・方策の目標と、ファームウェア・URDF・実機の止まり）

| 関節 | 動き | MuJoCo での方策の目標 | 範囲 |
| --- | --- | --- | --- |
| 肘ピッチ（左右） | −1.80 のまま | 左 −1.828〜−1.574、右 −1.849〜−1.420 | ファームウェア ±1.9024。実機の止まりは左 −2.01、右 −1.86（2026-10-18 に測った値）。右は止まりまで 0.011 rad（**未確認**：押し付けて熱くならないか） |
| 首ピッチ | −0.271〜−0.122 | −0.297〜−0.099（下の端で切り詰めが効く） | ファームウェア −0.2967〜0.7505 |
| 首ヨー | −0.277〜0.778 | −0.279〜0.807 | ファームウェア ±1.0297 |
| 右足首ロール | 0.3125〜0.345 | 0.154〜0.261 | URDF ±0.345。動きは上の端に触れる（validate の承認済みの例外）。MuJoCo の実際の角度は 0.351 まで |

腕・脚のほかの関節は、動きも目標もファームウェアの範囲（表がある 6 関節）の内側。

## MuJoCo での確認（masa-ubuntu、CPU、2026-11-28）

`scripts/check_react_mujoco.py`（booster_deploy の MujocoController、この task の設定と MJCF のまま）。誤差は手本の体の CSV（716 行）に対するもの。

| 条件 | 22 関節 RMS | 最大の 1 関節 | 首 / 腕 / 脚 RMS | 胴体の位置のずれ 平均 / 最大 | 結果 |
| --- | --- | --- | --- | --- | --- |
| T215 `runs/run_nodelay.csv`（遅れなし、頭 4.62 kg） | 2.983° | 11.62° | 1.26 / 1.83 / 3.71° | 2.38 / 3.41 cm | 立って最後まで |
| この task、手本の最初のコマから | 2.983° | 11.62° | 1.26 / 1.83 / 3.71° | 2.38 / 3.41 cm | 立って最後まで。T215 との差は 1 歩ずつで RMS 2.4×10⁻⁶°（最大 4.8×10⁻⁵°） |
| 同じ、動きのあと 10 秒 | 2.983° | 11.62° | 同じ | 同じ | 動きのあとも立つ（胴体の傾き 3.4° まで） |
| K1 の手順（吊って X、下ろして 2 秒、A、あと 10 秒） | 2.937° | 10.90° | 1.28 / 1.85 / 3.64° | 6.05 / 7.38 cm | 固定姿勢で立ち（高さ 0.437 m、傾き 5.0°）、最後まで立つ |
| 同じで、A まで 30 秒待つ | 2.976° | — | — | — | 同じ |

T215 と同じ結果になる理由：方策（重みが同じ）、動き、頭の質量・慣性、armature、トルク上限、首の切り詰め、物理の刻み 2 ms・方策 50 Hz が同じ。T215 が実行時に足していて、この task に無いものは、トルクと速さの曲線と、float64 の PD の計算だけ。遅れなしの条件ではトルクが曲線に当たらない（T215 の `sat_frac` がすべて 0）ので、曲線は結果を変えない。PD の計算の桁の差が、上の 10⁻⁶° の差になっている。胴体の位置のずれが K1 の手順で大きいのは、下ろした位置が手本の位置からずれるため（方策の入力に胴体の位置は無い）。

MuJoCo での関節トルクの最大（方策の 1 歩ごとの最後の刻み）：首ピッチ 3.4 N·m（K1 の手順では 3.9 N·m）、膝 19 N·m（同 31 N·m、A の直後）。

結果は `tests/fixtures/pikachu_react/mujoco_ref.json` に残した。`tests/test_pikachu_react.py` が、MuJoCo と booster_assets がある所（masa-ubuntu）でこれを流し直して比べる。無い所では飛ばす。

試験：`uv run tests/test_pikachu_react.py`（このPC：5 通り、MuJoCo の比較は skip）、masa-ubuntu の `env_isaaclab` の python で 6 通りすべて通る。

## ほかの task を壊さない作り

`scripts/deploy.py` は `tasks/` の下の全モジュールを import し、1 つでも失敗すると止まる。この task のコードは、`__init__.py` の無い `lib/` に置いた。`pkgutil.walk_packages` は `lib/` の中へ入らないので、deploy.py が直接 import するのは `tasks/pikachu_react/__init__.py` だけになる。そこでは import と設定の組み立てを try で囲み、失敗したら `[WARN] tasks.pikachu_react: k1_pikachu_react is not registered: …` と出して続ける（このとき `--task k1_pikachu_react` は unknown task になる）。試験で、`lib/react.py` を import できない状態を作り、ほかの task が登録されることを確かめている。

## 開始の合図（⑨）

`PIKA_START_SIGNAL=udp://127.0.0.1:PORT` のとき、方策の最初の 1 歩の直後（最初の指令を送る直前）に、JSON を 1 つ UDP で送る。中身は `event`、`task`、`run`（方策を動かすたびに新しい id）、`frame0_unix_ns`（動きのコマ 0 の指令を作り始めた時刻、CLOCK_REALTIME）、`sent_unix_ns`、`motion_frames`、`policy_dt`。送り先はループバックだけを受け付ける。値の誤りや送りの失敗は stderr に 1 回出すだけで、方策は止めない。このPCで送りにかかる時間は中央値 5 µs（2000 回、最大 130 µs）。

## K1 で最初に確かめること

吊って DAMP から X → A の手順は idle と同じ（PREP は使わない）。次はどれも **未確認**。

1. `check-runtime` で react の行が出ること（K1 の torch で、この TorchScript と npz が読めるか）。
2. X のあと、吊ったまま 10 秒：右足首ロール（0.28 で保つ）が振動しないか、首（kp 40・kd 1.5、頭 4.62 kg）が垂れないか、トルクが抜けないか（2026-10-18 は PREP と DAMP からの X のあとで首のトルクが抜けた。原因は不明）。
3. 下ろして、固定姿勢のまま立つか（MuJoCo では立つ。脚の姿勢は idle_shuffle の固定姿勢と同じ）。
4. A のあと：方策が 50 Hz で進むか（`has not started` / `has not stepped` が出ないか）、倒れないか、足首の振動。首ピッチは MuJoCo で最大 3.4〜3.9 N·m（上限 6）。
5. 右肘ピッチが止まり（−1.86）に押し付けられて熱くならないか（方策の目標は MuJoCo で −1.849 まで）。`k1_motor_diag` の温度を見る。
6. 動きのあと、最後のコマを保って立っていられるか（学習では見ていない状態）。L2 + Back の前にクレーンでたるみを詰める。
7. 足首の kd を学習の 4.26 のままでよいか（`k1_idle_real_kd100` は 2.13）。
8. ⑨：watcher の `face_lag_ms`（顔の遅れ）と、顔の制御と方策を同時に動かしたときの K1 の CPU（`summarize_k1_load.py`）。
