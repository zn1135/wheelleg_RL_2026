# 从本机连接已有的 Colab GPU

网页提示“代码执行程序已断开连接”时，先查后台会话，再看训练轮数是否继续增长。网页断开后，通过 Colab CLI 提交的训练仍可能在运行。此时重复提交可能启动第二个训练进程。

## 1. 确认账号和实际卡型

以下命令在本机 Linux 终端执行。本项目实测使用 Google Colab CLI 0.8.1。

```bash
# 若 Codex 终端提示无法访问系统密钥环，先接入当前用户的桌面会话。
export XDG_RUNTIME_DIR="/run/user/$(id -u)"
export DBUS_SESSION_BUS_ADDRESS="unix:path=$XDG_RUNTIME_DIR/bus"
colab whoami | grep '^Email:'
colab sessions
colab usage
```

核对邮箱与笔记本右上角的账号一致。看 `Hardware` 确认实际分配的卡型，网页里选了 G4 也可能被分配其他卡。只允许 G4 时，看到其他卡型就不要启动训练。若已有目标会话，无需运行 `colab new` 或抢卡脚本。

## 2. 复用网页开的会话

如果输出是 `[名称] 实例标识 | Hardware: G4`，把方括号内的名称赋给 `sess`，直接跳到第 3 步。

如果输出以 `[?]` 开头，说明后台已有机器，本机 CLI 还没有给它命名。下面示例只给指定的 G4 会话登记本地名称，不申请新卡。把 `endpoint` 改成 `[?]` 后面、竖线前面的实例标识。

```bash
sess=walk-g4
endpoint='替换为实际实例标识'
# 使用 uv 安装的 Colab CLI 自带的 Python，只处理 CLI 会话。
cli_python="$(dirname "$(readlink -f "$(command -v colab)")")/python"
"$cli_python" - "$endpoint" "$sess" <<'PY'
import sys
from colab_cli.common import state
from colab_cli.state import SessionState

endpoint, name = sys.argv[1:]
matches = [a for a in state.client.list_assignments()
           if a.endpoint == endpoint and a.accelerator.value == 'G4']
if len(matches) != 1 or state.store.get(name):
    raise SystemExit('请核对实例标识、实际卡型和本地名称是否已占用')
a = matches[0]
info = a.runtime_proxy_info
state.store.add(SessionState(name=name, endpoint=a.endpoint, variant=a.variant.name,
    accelerator=a.accelerator.value, machine_shape=a.machine_shape.name,
    url=info.url, token=info.token, token_expires_at=info.expires_at()))
PY
colab sessions
```

成功时同一个实例前的 `[?]` 会变成 `[walk-g4]`。这一步使用 CLI 内部接口，版本变化时先核对接口。不要把令牌或本机会话配置上传到仓库。

## 3. 查看运行状态和实际进度

```bash
sess=walk-g4  # 已命名的会话改用实际名称
colab status -s "$sess"
colab ls -s "$sess" /content
```

`BUSY` 表示有命令在执行。要确认训练还在推进，把下面路径替换为这次运行的远端日志，间隔至少一个日志输出周期读取两次，比较 `iteration`。下载日志不会向正在训练的内核提交新任务。

```bash
remote_log=/content/Wheel-Legged-Gym/artifacts/fudan_ppo_walk/实验目录/train.log
local_log=$(mktemp)
colab download -s "$sess" "$remote_log" "$local_log" && tail -n 3 "$local_log"
```

轮数增长就保留现有会话。若轮数停住，先检查日志末尾的报错和最新模型文件。若后台已没有会话，先确认登录账号，再用已回传并校验的完整模型恢复，扣除已经训练的轮数。

## 4. 新任务如何通过命令行运行

仅在已确认训练预算、环境已准备好且没有重复训练时执行。在空闲会话里用以下命令核对显卡。

```bash
echo '!nvidia-smi --query-gpu=name,memory.free --format=csv' | colab exec -s "$sess"
```

将本次已核对的训练命令写入本机 `train.cell`，首行写 `%%bash`，随后切到远端仓库根目录。用 `mjlab_training/.venv/bin/python scripts/colab/run_foreground.py --log-file <本次新日志路径> -- <训练命令>` 在内核前台运行，再从本机执行 `colab exec -s "$sess" --timeout 0 < train.cell`。用另一个终端按第 3 步查看进度。

`--timeout 0` 只关闭 CLI 等待输出的超时。Colab 仍可能回收实例，定期回传完整模型和日志，并在释放会话前核对文件校验值。
