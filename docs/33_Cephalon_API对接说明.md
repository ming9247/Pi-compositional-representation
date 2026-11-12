# 33 Cephalon（端脑云）算力 API 对接说明

> 日期：2026-11-09　｜　客户端：[scripts/cephalon_api.py](../scripts/cephalon_api.py)　｜　密钥模板：[secrets/cephalon.json](../secrets/cephalon.json)（已 gitignore）
> 用途：用 API 直接**创建 GPU 任务 → 轮询到可用 → 取 SSH/访问信息 → 训练 → 关闭**，省去手动点控制台，跑完自动关机省钱。

---

## 1. 你需要提供什么（唯一阻塞项）
在 **https://cephalon.cloud/api** 页面拿到**密钥对**：
- `Hmac-Key`：32 位十六进制
- `Hmac-Secret (Value)`：64 位十六进制

填入 `secrets/cephalon.json` 的 `hmac_key` / `hmac_secret`（或直接发我代填）。**飞书那套不用了**（之前误解，`secrets/feishu_*` 可忽略/删除）。

> 不需要你手动"创建应用"：这里的"应用(Mission)"就是 API 创建的 GPU 任务，有密钥对即可直接开。

## 2. 签名（已实现，对齐官方 Go 示例）
```
body_s  = ""                                   # body 为空或 "{}"
body_s  = json.dumps(body, sort_keys=True, separators=(",",":"), ensure_ascii=False)   # 键排序、紧凑
strData = request_path + body_s
msg     = json.dumps(strData, ensure_ascii=False)   # 再当字符串 JSON 编码（加引号/转义）
Hmac    = HMAC_SHA256(secret, msg).hexdigest()
```
请求头：`Hmac-Key`、`Hmac`、必要时 `Authorization: Bearer <JWT>`。

## 3. 接口（本流程只用到 3 个）
| 动作 | 方法/路径（host=`prod.unicorn.org.cn`） | body |
|---|---|---|
| 批量创建 | `POST /cephalon/user-center/v1/user/missions/batch` | `{batch_size,type,gpu_version,gpu_num}` |
| 查询信息 | `GET /cephalon/user-center/v1/user/missions/{id}` | — |
| 批量关闭 | `PUT /cephalon/user-center/v1/user/missions/close/batch` | `{ids:[...]}` |

查询返回关键字段：`state`（waiting/doing/**supplying**/succeed/failed/canceled）、`urls`、`username`、`password`、`gpu_version`。**`supplying` 起开始计费**，也是可用状态。

## 4. 我们的执行流程
```bash
# 0) 免费自检（GET 负载均衡列表，不产生费用）——验证密钥/签名
python scripts/cephalon_api.py selftest

# 1) 创建 1 台 4090（type 先试 ssh）
python scripts/cephalon_api.py create --type ssh --gpu RTX4090 --num 1

# 2) 轮询到 supplying，拿到 urls/username/password
python scripts/cephalon_api.py watch --id <返回的任务id>

# 3) 用拿到的 SSH 信息，走 deploy/remote_deploy.py 上传+装环境+训练 π
#    （脚本会先跑 100 步 CLIP 冒烟，再 15 万步 π 60M，再采样）

# 4) 训完立刻关闭（停止计费），结果先回传
python scripts/cephalon_api.py close --id <任务id>
```
创建的任务 id 会记录到 `runs/cloud/cephalon_state.json`，防止忘记关。

## 5. 待确认的两个缺口（会影响能否全自动）
1. **任务类型/镜像**：`ssh`（纯 SSH，便于我 paramiko 自动化，但**是否内置 torch 未知**）vs `jp`（Jupyter 普通版，**内置 torch**，但通常是网页终端、未必有裸 SSH）。→ 建议先用 `ssh` 试；若里面没 torch，`remote_setup` 会 `pip install torch`（慢）或改用 `jp`。
2. **Authorization JWT**：官方文档里"查询/关闭"标了要 `Authorization: Bearer <JWT>`，但没写怎么获取。可能是网页登录态里的 token。→ 若纯 HMAC 能查通就不用管；若报 401，需要你从浏览器（登录 cephalon.cloud 后 F12→Application/localStorage 或 Network 请求头）复制那个 Bearer token 给我，填进 `authorization_token`。

## 6. 费用与安全
- 按 CEP（脑力值）计费，**`supplying` 即开始扣费**；用完务必 `close`。任务超时也会自动关闭。
- 创建前确认余额充足（你当前约 15,577 脑力值 ≈ ¥15.6 ≈ 4090 7.5h）。
- 密钥只在 `secrets/`（已 .gitignore），不入库、不外传。
