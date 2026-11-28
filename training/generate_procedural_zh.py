#!/usr/bin/env python3
"""Generate license-clean synthetic Chinese procedural/instruction data.

These examples target capabilities that are awkward to obtain by free-form web
or teacher generation: exact arithmetic, simple logical rules, and common
programming operations. They are template-generated but intentionally varied.
"""
import argparse
import json
import random
from pathlib import Path


def row(user, assistant):
    return {"user": user.strip(), "assistant": assistant.strip()}


def add_unique(rows, seen, user, assistant):
    key = user.strip()
    if key in seen:
        return
    seen.add(key)
    rows.append(row(user, assistant))


def generate(seed=20261129):
    rng = random.Random(seed)
    rows = []
    seen = set()

    # Exact arithmetic and price/percentage calculations.
    for _ in range(90):
        a, b = rng.randint(2, 12), rng.randint(2, 12)
        form = rng.choice(["{a}乘以{b}等于多少", "{a}乘{b}是多少", "计算{a}×{b}"])
        add_unique(rows, seen, form.format(a=a, b=b), f"{a}乘以{b}等于{a*b}。")
    for _ in range(50):
        a, b = rng.randint(20, 300), rng.randint(10, 200)
        if rng.random() < 0.5:
            add_unique(rows, seen, f"{a}加{b}等于多少", f"{a}加{b}等于{a+b}。")
        else:
            a, b = max(a, b), min(a, b)
            add_unique(rows, seen, f"{a}减{b}等于多少", f"{a}减{b}等于{a-b}。")
    for _ in range(45):
        price = rng.choice([2, 3, 4, 5, 6, 8, 10, 12, 15, 20])
        n = rng.randint(2, 9)
        item = rng.choice(["苹果", "橙子", "本子", "铅笔", "鸡蛋", "面包"])
        q = rng.choice([
            f"{item}{price}元一个，买{n}个多少钱",
            f"一个{item}{price}元，买{n}个要多少钱",
            f"{item}每个{price}元，{n}个一共多少元",
        ])
        add_unique(rows, seen, q, f"{price}×{n}={price*n}，一共{price*n}元。")
    for n in [20, 40, 60, 80, 100, 120, 160, 200, 240, 300]:
        for pct in [10, 20, 25, 50, 75]:
            val = n * pct // 100
            add_unique(rows, seen, f"{n}的{pct}%是多少", f"{n}的{pct}%是{val}。计算方法是{n}×{pct}%＝{val}。")
    conversions = [
        ("1千米等于多少米", "1千米等于1000米。"), ("2.5千米等于多少米", "2.5千米等于2500米。"),
        ("1小时等于多少分钟", "1小时等于60分钟。"), ("2小时30分钟等于多少分钟", "2小时30分钟等于150分钟。"),
        ("1千克等于多少克", "1千克等于1000克。"), ("500克等于多少千克", "500克等于0.5千克。"),
    ]
    for u, a in conversions:
        add_unique(rows, seen, u, a)

    # Ordering and simple comparison inference.
    items = ["苹果", "橘子", "香蕉", "梨子", "桃子", "西瓜"]
    attrs = [("贵", "便宜", "价格"), ("重", "轻", "重量"), ("快", "慢", "速度"), ("高", "矮", "高度")]
    for _ in range(80):
        x, y, z = rng.sample(items, 3)
        more, less, noun = rng.choice(attrs)
        ask_super = rng.choice([more, less])
        if ask_super == more:
            answer_item = x
            order = f"{x}最{more}，{y}居中，{z}最{less}"
        else:
            answer_item = z
            order = f"{x}最{more}，{y}居中，{z}最{less}"
        q = f"{x}比{y}{more}，{y}比{z}{more}，哪个最{ask_super}"
        add_unique(rows, seen, q, f"{answer_item}最{ask_super}。按{noun}排序是：{order}。")

    # Modus ponens / necessary-condition / simple syllogism patterns.
    scenarios = [
        ("下雨", "带伞"), ("加班", "不去"), ("天冷", "穿外套"), ("停电", "点蜡烛"),
        ("感冒", "多喝水"), ("迟到", "道歉"), ("太累", "休息"), ("考试通过", "庆祝"),
    ]
    for cond, act in scenarios:
        add_unique(rows, seen, f"如果{cond}我就{act}，今天{cond}了，我{act}吗", f"按你的规则，{cond}就{act}。今天{cond}了，所以应该{act}。")
    animals = ["猫", "狗", "鸟", "鱼", "兔子"]
    props = ["怕水", "会睡觉", "需要吃东西", "会呼吸", "喜欢安静"]
    names = ["咪咪", "花花", "小白", "豆豆", "团团"]
    for _ in range(45):
        animal, prop, name = rng.choice(animals), rng.choice(props), rng.choice(names)
        q = f"如果所有{animal}都{prop}，{name}是{animal}，{name}{prop}吗"
        add_unique(rows, seen, q, f"会。因为所有{animal}都{prop}，而{name}是{animal}，所以{name}也{prop}。")
    add_unique(rows, seen, "只有完成作业才能出去玩，小明没完成作业，他能出去玩吗", "不能。完成作业是出去玩的必要条件，小明没完成作业，所以不能出去玩。")
    add_unique(rows, seen, "只有年满18岁才能投票，小李16岁，他能投票吗", "不能。年满18岁是投票的必要条件，小李只有16岁，所以不能投票。")
    add_unique(rows, seen, "如果所有猫都怕水，咪咪是猫，咪咪怕水吗", "会。因为所有猫都怕水，而咪咪是猫，所以咪咪也怕水。")
    add_unique(rows, seen, "苹果3元一个，买4个多少钱", "3×4=12，一共12元。")
    add_unique(rows, seen, "9乘以7等于多少", "9乘以7等于63。")

    # High-frequency Python operations. Several natural phrasings intentionally
    # map to the same concise idiom.
    py_examples = [
        ("用 Python 怎么反转一个列表", "可以用切片：reversed_list = my_list[::-1]。也可以用 list(reversed(my_list))。"),
        ("Python 列表怎么倒序", "用 my_list[::-1] 可以得到倒序新列表；my_list.reverse() 则会原地反转。"),
        ("Python 怎么合并两个字典", "Python 3.9 以后可以用 merged = dict1 | dict2；也可以写 merged = {**dict1, **dict2}。"),
        ("Python 合并字典的简便方法", "可以用字典解包：merged = {**dict1, **dict2}。后面的同名键会覆盖前面的值。"),
        ("Python 怎么对列表排序", "用 sorted_list = sorted(my_list) 得到新列表；my_list.sort() 会原地排序。"),
        ("Python 怎么求列表长度", "使用 len(my_list)，它会返回列表中的元素个数。"),
        ("Python 怎么求列表元素的和", "使用 total = sum(my_list)。列表元素都必须是可相加的数字。"),
        ("Python 怎么找列表最大值", "使用 max(my_list)；最小值则用 min(my_list)。"),
        ("Python 怎么给列表末尾添加元素", "使用 my_list.append(item)。它会原地修改列表。"),
        ("Python 怎么删除列表最后一个元素", "使用 my_list.pop()。它会删除并返回最后一个元素。"),
        ("Python 怎么遍历字典的键和值", "可以写：for key, value in my_dict.items():，在循环中同时使用键和值。"),
        ("Python 怎么检查键是否在字典里", "使用 if key in my_dict:。这是判断字典键是否存在的常用方法。"),
        ("Python 怎么拼接字符串列表", "使用 separator.join(items)，例如 result = \",\".join([\"a\", \"b\"])。"),
        ("Python 怎么按空格拆分字符串", "使用 text.split()。不传参数时会按任意空白字符拆分。"),
        ("Python 怎么替换字符串内容", "使用 text.replace(old, new)，它会返回替换后的新字符串。"),
        ("Python 怎么把字符串转成小写", "使用 text.lower()；转成大写则使用 text.upper()。"),
        ("Python 怎么读取文本文件", "可以用 with open(path, \"r\", encoding=\"utf-8\") as f: text = f.read()。"),
        ("Python 怎么去重并保持顺序", "可以写 unique = list(dict.fromkeys(items))，它会保留元素第一次出现的顺序。"),
        ("Python 怎么同时遍历索引和元素", "使用 for index, item in enumerate(items):。索引默认从 0 开始。"),
        ("Python 怎么同时遍历两个列表", "使用 for a, b in zip(list1, list2):。长度不同时会在较短列表结束处停止。"),
    ]
    for u, a in py_examples:
        add_unique(rows, seen, u, a)
    # Add variable-specific phrasings for a few core operations.
    for var in ["nums", "items", "data", "arr"]:
        add_unique(rows, seen, f"Python 中怎么反转 {var} 列表", f"可以写 reversed_list = {var}[::-1]，这会返回反转后的新列表。")

    # Git, SQL, Linux and general computing.
    tech_examples = [
        ("Git 怎么撤销最后一次提交", "如果还没有推送，可以用 git reset --soft HEAD~1 撤销提交并保留改动；已经推送时通常用 git revert HEAD。"),
        ("Git 怎么撤销最后一次提交但保留改动", "如果还没有推送，可以用 git reset --soft HEAD~1。它会撤销提交但保留暂存改动。"),
        ("Git 怎么撤销最后一次本地提交", "未推送时可用 git reset --soft HEAD~1 保留改动，或 git reset --hard HEAD~1 完全丢弃改动。"),
        ("Git 已经推送后怎么撤销提交", "已经推送时通常用 git revert HEAD，生成一个反向提交，而不是改写公开历史。"),
        ("Git 怎么查看当前状态", "使用 git status，可以查看当前分支、暂存区和未跟踪文件。"),
        ("Git 怎么创建并切换新分支", "使用 git checkout -b branch_name，或较新的 git switch -c branch_name。"),
        ("Git 怎么查看提交历史", "使用 git log；想看得简洁些可以用 git log --oneline。"),
        ("SQL 里的 WHERE 有什么用", "WHERE 用来筛选满足条件的行，例如 SELECT * FROM users WHERE age >= 18。"),
        ("SQL 怎么按某列排序", "使用 ORDER BY，例如 SELECT * FROM users ORDER BY age DESC 表示按年龄降序。"),
        ("SQL 怎么限制返回行数", "在 MySQL 等数据库中可以用 LIMIT，例如 SELECT * FROM users LIMIT 10。"),
        ("SQL 怎么去重查询", "使用 SELECT DISTINCT column_name FROM table_name，可以去掉重复值。"),
        ("SQL 的 JOIN 有什么用", "JOIN 用来按关联条件合并多张表的数据，最常见的是 INNER JOIN 和 LEFT JOIN。"),
        ("Linux 怎么查看当前目录", "使用 pwd，它会打印当前工作目录的完整路径。"),
        ("Linux 怎么查看文件列表", "使用 ls；加上 -l 可以查看权限、大小和修改时间等详细信息。"),
        ("Linux 怎么复制文件", "使用 cp source target。复制目录通常需要加 -r，例如 cp -r dir1 dir2。"),
        ("Linux 怎么移动或重命名文件", "使用 mv old_path new_path。它既可以移动文件，也可以重命名。"),
        ("Linux 怎么查看磁盘空间", "使用 df -h 查看文件系统空间，用 du -sh path 查看目录占用。"),
        ("什么是缓存", "缓存是把常用数据放在读取更快的地方，下次需要时直接取用，从而减少重复计算或慢速读取。"),
        ("什么是 API", "API 是程序之间约定好的调用接口，规定如何发送请求、传递参数以及接收返回结果。"),
        ("什么是过拟合", "过拟合是模型过度记住训练数据的细节和噪声，导致在训练集上表现好、在新数据上表现差。"),
        ("神经网络的权重是什么", "权重是神经网络中可调节的数值参数。训练过程就是不断调整权重，让模型输出更接近目标。"),
    ]
    for u, a in tech_examples:
        add_unique(rows, seen, u, a)

    # Simple translation and rewriting. Keep examples short enough for seq=256.
    translations = [
        ("我明天想去图书馆", "I want to go to the library tomorrow."),
        ("今天天气很好", "The weather is very nice today."),
        ("我晚上要在家学习", "I am going to study at home tonight."),
        ("她每天早上跑步", "She goes running every morning."),
        ("我们下周去北京", "We are going to Beijing next week."),
        ("他正在看一本书", "He is reading a book."),
        ("我喜欢喝茶", "I like drinking tea."),
        ("请把门关上", "Please close the door."),
        ("这个问题很难", "This question is very difficult."),
        ("谢谢你的帮助", "Thank you for your help."),
    ]
    for zh, en in translations:
        add_unique(rows, seen, f"把“{zh}”翻译成英文", en)
        add_unique(rows, seen, f"“{zh}”用英语怎么说", f"可以说：{en}")
    rewrites = [
        ("你今天必须给我答复", "麻烦您今天给我一个答复，谢谢您。"),
        ("你快点把文件发给我", "麻烦您尽快把文件发给我，谢谢。"),
        ("这个方案不行", "这个方案可能还需要调整，我们可以再讨论一下。"),
        ("你现在就过来", "方便的话，请您现在过来一下。"),
        ("别迟到了", "请尽量准时到达，谢谢配合。"),
    ]
    for src, dst in rewrites:
        add_unique(rows, seen, f"帮我把“{src}”改得更礼貌", f"可以改为：“{dst}”")

    rng.shuffle(rows)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--seed", type=int, default=20261129)
    args = ap.parse_args()
    rows = generate(args.seed)
    with open(args.out, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"wrote {len(rows)} rows to {args.out}")


if __name__ == "__main__":
    main()
