import json
from fractions import Fraction
from time import perf_counter
import tracemalloc


def to_fraction(value):
    try:
        return Fraction(str(value))
    except (ValueError, ZeroDivisionError):
        raise ValueError(f"Некорректное числовое значение: '{value}'")


def json_data(filename):
    try:
        with open(filename) as file:
            raw = json.load(file)
    except FileNotFoundError:
        raise FileNotFoundError(f"Файл исходных данных не найден: {filename}")

    required_top_level = {"description", "stages", "initial_state", "assets", "scenarios"}
    missing = required_top_level - raw.keys()
    if missing:
        raise ValueError(f"В JSON отсутствуют обязательные поля: {sorted(missing)}")

    asset_keys = list(raw["assets"])
    if not asset_keys:
        raise ValueError("В исходных данных должен быть хотя бы один актив.")

    if set(raw["initial_state"]) != set(asset_keys) | {"money"}:
        raise ValueError(
            "Поля initial_state должны совпадать с обозначениями активов "
            "и содержать поле money."
        )

    assets = {}
    for key, asset in raw["assets"].items():
        for field in ("name", "package_size", "commission", "min_balance"):
            if field not in asset:
                raise ValueError(f"Для актива {key} отсутствует поле {field}.")

        package_size = to_fraction(asset["package_size"])
        commission = to_fraction(asset["commission"])
        min_balance = to_fraction(asset["min_balance"])

        if package_size <= 0:
            raise ValueError(f"Размер пакета актива {key} должен быть положительным.")
        if not 0 <= commission < 1:
            raise ValueError(f"Комиссия актива {key} должна быть в диапазоне [0, 1).")
        if min_balance < 0:
            raise ValueError(f"Минимальный остаток актива {key} не может быть отрицательным.")

        assets[key] = {
            "name": asset["name"],
            "package_size": package_size,
            "commission": commission,
            "min_balance": min_balance,
        }

    initial_state = tuple(to_fraction(raw["initial_state"][key]) for key in (asset_keys + ["money"]))

    if any(value < 0 for value in initial_state):
        raise ValueError("Начальные значения не могут быть отрицательными.")

    stages = raw["stages"]
    if not stages.isdigit() or int(stages) <= 0:
        raise ValueError("Количество этапов должно быть положительным целым числом.")
    stages = int(stages)

    if set(raw["scenarios"]) != {str(stage) for stage in range(1, stages + 1)}:
        raise ValueError("Для каждого этапа должен быть задан свой набор сценариев.")

    scenarios = {}
    for stage in range(1, stages + 1):
        stage_scenarios = raw["scenarios"][str(stage)]
        if not stage_scenarios:
            raise ValueError(f"Для этапа {stage} не задано ни одного сценария.")

        scenarios[stage] = []
        probability_sum = 0

        for scenario in stage_scenarios:
            probability = to_fraction(scenario["probability"])
            if probability < 0:
                raise ValueError("Вероятность сценария не может быть отрицательной.")
            probability_sum += probability

            coefficients_raw = scenario["coefficients"]
            if set(coefficients_raw) != set(asset_keys):
                raise ValueError(f"В сценарии этапа {stage} набор коэффициентов не совпадает с набором активов.")

            coefficients = {key: to_fraction(coefficients_raw[key]) for key in asset_keys}
            if any(value < 0 for value in coefficients.values()):
                raise ValueError("Коэффициенты изменения стоимости не могут быть отрицательными.")

            scenarios[stage].append({
                "name": scenario["name"],
                "probability": probability,
                "coefficients": coefficients,
            })

        if probability_sum != 1:
            raise ValueError(f"Сумма вероятностей сценариев этапа {stage} равна "
                             f"{probability_sum}, а должна быть равна 1.")

    return {
        "description": raw["description"],
        "stages": stages,
        "asset_keys": asset_keys,
        "initial_state": initial_state,
        "assets": assets,
        "scenarios": scenarios,
    }


def generate_actions(state, assets, asset_keys):
    asset_count = len(asset_keys)
    balances = state[:asset_count]
    money = state[-1]

    max_sales = []
    for index, key in enumerate(asset_keys):
        asset = assets[key]
        available_to_sell = balances[index] - asset["min_balance"]
        max_count = max(0, available_to_sell // asset["package_size"])
        max_sales.append(max_count)

    actions = []

    def enumerate_sales(index, sales_vector, cash_after_sales):
        if index == asset_count:
            enumerate_purchases(
                0,
                sales_vector,
                [],
                cash_after_sales
            )
            return

        key = asset_keys[index]
        asset = assets[key]
        package_size = asset["package_size"]
        commission = asset["commission"]

        for sale_count in range(-max_sales[index], 1):
            sold_packages = -sale_count
            proceeds = sold_packages * package_size * (1 - commission)
            sales_vector.append(sale_count)
            enumerate_sales(
                index + 1,
                sales_vector,
                cash_after_sales + proceeds
            )
            sales_vector.pop()

    def enumerate_purchases(index, sales_vector, purchases_vector, available_money):
        if index == asset_count:
            actions.append(tuple(
                sales_vector[i] + purchases_vector[i]
                for i in range(asset_count)
            ))
            return

        key = asset_keys[index]
        asset = assets[key]

        if sales_vector[index] < 0:
            purchases_vector.append(0)
            enumerate_purchases(
                index + 1,
                sales_vector,
                purchases_vector,
                available_money
            )
            purchases_vector.pop()
            return

        package_cost = asset["package_size"] * (1 + asset["commission"])
        max_purchases = max(0, available_money // package_cost)

        for purchase_count in range(max_purchases + 1):
            spent = purchase_count * package_cost
            purchases_vector.append(purchase_count)
            enumerate_purchases(
                index + 1,
                sales_vector,
                purchases_vector,
                available_money - spent
            )
            purchases_vector.pop()

    enumerate_sales(0, [], money)
    return actions


def transition(state, action, scenario, assets, asset_keys):
    asset_count = len(asset_keys)
    balances = list(state[:asset_count])
    money = state[-1]

    for index, key in enumerate(asset_keys):
        package_count = action[index]
        if package_count >= 0:
            continue

        asset = assets[key]
        sold_value = (-package_count) * asset["package_size"]

        if balances[index] - sold_value < asset["min_balance"]:
            raise ValueError(f"Недопустимая продажа актива {key}: нарушен минимум.")

        proceeds = sold_value * (1 - asset["commission"])
        balances[index] -= sold_value
        money += proceeds

    for index, key in enumerate(asset_keys):
        package_count = action[index]
        if package_count <= 0:
            continue

        asset = assets[key]
        purchase_value = package_count * asset["package_size"]
        total_cost = purchase_value * (1 + asset["commission"])

        if money < total_cost:
            raise ValueError(f"Недопустимая покупка актива {key}: недостаточно денег.")

        balances[index] += purchase_value
        money -= total_cost

    for index, key in enumerate(asset_keys):
        balances[index] *= scenario["coefficients"][key]

    return tuple(balances) + (money,)


def bellman(stage, state, data, bellman_values, optimal_actions):
    key = (stage, state)

    start = perf_counter()

    if key in bellman_values:
        return bellman_values[key]

    if stage == data["stages"] + 1:
        result = sum(state)
        bellman_values[key] = result
        return result

    best_value = None
    best_action = None

    actions = generate_actions(state, data["assets"], data["asset_keys"])

    for action in actions:
        expected_value = 0

        for scenario in data["scenarios"][stage]:
            next_state = transition(
                state,
                action,
                scenario,
                data["assets"],
                data["asset_keys"]
            )
            expected_value += scenario["probability"] * bellman(
                stage + 1,
                next_state,
                data,
                bellman_values,
                optimal_actions
            )

        if best_value is None or expected_value > best_value:
            best_value = expected_value
            best_action = action

    if best_value is None:
        raise RuntimeError(f"Для состояния {state} на этапе {stage} нет допустимых действий.")

    bellman_values[key] = best_value
    optimal_actions[key] = best_action
    if stage == 3:
        print(perf_counter() - start)
    return best_value


def restore_strategy(initial_state, optimal_actions, scenarios, assets, asset_keys, stages):

    def build(stage, state):
        if stage == stages + 1:
            return {
                "stage": stage,
                "state": state,
                "terminal": True
            }

        key = (stage, state)
        if key not in optimal_actions:
            raise RuntimeError(
                f"Не найдено оптимальное действие для этапа {stage}, состояния {state}."
            )

        action = optimal_actions[key]
        branches = []

        for scenario in scenarios[stage]:
            next_state = transition(
                state, action, scenario, assets, asset_keys
            )
            branches.append({
                "scenario_name": scenario["name"],
                "probability": scenario["probability"],
                "next": build(stage + 1, next_state)
            })

        return {
            "stage": stage,
            "state": state,
            "action": action,
            "branches": branches
        }

    return build(1, initial_state)


def format_money(value):
    return f"{float(value):.2f}"


def print_action(action, assets, asset_keys):
    descriptions = []
    for count, key in zip(action, asset_keys):
        if count == 0:
            continue
        verb = "купить" if count > 0 else "продать"
        descriptions.append(f"{verb} {abs(count)} пак. «{assets[key]['name']}»")

    return "; ".join(descriptions) if descriptions else "ничего не делать"


def print_strategy(node, data, indent=""):
    if node.get("terminal"):
        print(f"{indent}Конечное состояние: {format_state(node['state'], data)}")
        print(f"{indent}Конечный капитал: {format_money(sum(node['state']))}")
        return

    action_text = print_action(
        node["action"], data["assets"], data["asset_keys"]
    )
    print(f"{indent}Этап {node['stage']}: {action_text}")

    for branch in node["branches"]:
        probability = branch["probability"]
        print(
            f"{indent}  Сценарий «{branch['scenario_name']}» "
            f"(p = {probability})"
        )
        print_strategy(branch["next"], data, indent + "    ")


def format_state(state, data):
    parts = []
    for index, key in enumerate(data["asset_keys"]):
        parts.append(f"{data['assets'][key]['name']}: {format_money(state[index])}")
    parts.append(f"Свободные деньги: {format_money(state[-1])}")
    return ", ".join(parts)


def solve(data):
    bellman_values = {}
    optimal_actions = {}

    # tracemalloc.start()
    start_time = perf_counter()

    best_value = bellman(
        1,
        data["initial_state"],
        data,
        bellman_values,
        optimal_actions
    )

    elapsed = perf_counter() - start_time

    # current_memory, peak_memory = tracemalloc.get_traced_memory()
    # tracemalloc.stop()

    strategy = restore_strategy(
        data["initial_state"],
        optimal_actions,
        data["scenarios"],
        data["assets"],
        data["asset_keys"],
        data["stages"]
    )

    initial_capital = sum(data["initial_state"])
    expected_profit = best_value - initial_capital
    profitability = expected_profit / initial_capital * 100 if initial_capital else 0

    print(f"\nРезультат решения: {data['description']}")
    print(f"Начальный капитал: {format_money(initial_capital)}")
    print(f"Максимальный ожидаемый конечный капитал: {format_money(best_value)}")
    print(f"Ожидаемая прибыль: {format_money(expected_profit)}")
    print(f"Ожидаемая доходность: {format_money(profitability)} %")

    print("\nОптимальная стратегия:")
    print_strategy(strategy, data)

    print("\nСтатистика:")
    print(f"Вычислено состояний функции Беллмана: {len(bellman_values)}")
    print(f"Сохранено оптимальных действий: {len(optimal_actions)}")
    print(f"Время вычисления: {elapsed:.6f} сек.")
    # print(f"Текущее использование памяти: {current_memory / 1024:.2f} КБ")
    # print(f"Пиковое использование памяти: {peak_memory / 1024:.2f} КБ")


def print_menu():
    print("\n1. Решить вариант")
    print("2. Завершить")


def main():
    while True:
        print_menu()
        choice = input("Введите номер выбранного действия: ").strip()

        if choice == "1":
            data = json_data("variant.json")
            solve(data)

        elif choice == "2":
            break

        else:
            print("Некорректный ввод.")


if __name__ == "__main__":
    main()
