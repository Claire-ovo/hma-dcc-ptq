import argparse
import subprocess
import re
import numpy as np
import sys

def main():
    parser = argparse.ArgumentParser(description="Universal Auto Seed Runner for PTQ baselines")
    parser.add_argument('--cmd', type=str, required=True, help='基础运行命令，请用双引号括起来 (不要带 --seed 参数)')
    parser.add_argument('--seeds', type=int, nargs='+', default=[1005, 1029, 2023], help='要测试的随机种子列表')
    args = parser.parse_args()

    results = []

    for seed in args.seeds:
        print(f"\n{'='*65}")
        print(f"🚀 开始执行独立实验 -> 随机种子 (Seed): {seed}")
        print(f"{'='*65}")

        # 拼接完整的命令，动态注入 --seed 参数
        full_cmd = f"{args.cmd} --seed {seed}"
        print(f"[*] 实际执行指令: {full_cmd}\n")

        # 运行子进程并实时捕获输出
        process = subprocess.Popen(full_cmd, shell=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)

        final_acc = None
        for line in process.stdout:
            # 实时将基线代码的日志输出到您的终端，不会黑屏等待
            sys.stdout.write(line)
            sys.stdout.flush()

            # 强大的正则匹配：兼容绝大多数 PyTorch/ImageNet 代码的输出格式
            # 可以匹配: "Final Acc@1 52.78", "Acc@1: 52.78", "Acc: 52.78%" 等
            match = re.search(r'(?:Final Acc@1|Acc@1[: ]*|Acc[: ]*)([0-9]{1,2}\.[0-9]{2,4})', line)
            if match:
                # 不断更新，最后一次匹配到的通常就是最终测试精度
                final_acc = float(match.group(1))

        process.wait()

        if final_acc is not None:
            print(f"\n[✔] 成功提取到 Seed {seed} 的最终精度: {final_acc:.2f}%")
            results.append(final_acc)
        else:
            print(f"\n[!] 警告: Seed {seed} 未能匹配到最终精度，请手动查阅上方日志。")

    # ==========================================
    # 统计并输出最终写入论文的数据
    # ==========================================
    if results:
        mean_acc = np.mean(results)
        std_acc = np.std(results)
        print(f"\n\n{'*'*65}")
        print(f"🎉 全部 Seed 独立实验执行完毕！(共 {len(results)} 次有效结果)")
        print(f"[*] 测试的 Seeds 列表 : {args.seeds}")
        print(f"[*] 所有的绝对精度值  : {[f'{x:.2f}' for x in results]}")
        print(f"\n📝 最终可直接写入表格的数据格式 (Mean ± Std):")
        print(f"    >>>  {mean_acc:.2f} ± {std_acc:.2f}  <<<")
        print(f"{'*'*65}\n")
    else:
        print("\n[!] 未能提取到任何有效数据，请检查命令或正则匹配规则。")

if __name__ == '__main__':
    main()