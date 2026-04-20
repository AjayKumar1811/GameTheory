from __future__ import annotations

import math
import random
from dataclasses import dataclass, replace
from typing import Iterable


@dataclass
class Customer:
    customer_id: int
    x: float
    y: float
    value: float
    wait_sensitivity: float
    price_sensitivity: float
    patience: float
    urgency: float


@dataclass
class Restaurant:
    restaurant_id: int
    x: float
    y: float
    price: float
    prep_time: float
    quality: float


@dataclass
class Agent:
    agent_id: int
    x: float
    y: float
    available_at: float = 0.0
    orders_completed: int = 0


def _rng(seed: int = 42) -> random.Random:
    return random.Random(seed)


def logistic(value: float) -> float:
    return 1 / (1 + math.exp(-value))


def generate_customers(
    num_customers: int,
    city_size: int,
    value_min: float,
    value_max: float,
    sensitivity_min: float,
    sensitivity_max: float,
    num_restaurants: int,
):
    rng = _rng(11)
    return [
        Customer(
            customer_id=index + 1,
            x=rng.uniform(0, city_size),
            y=rng.uniform(0, city_size),
            value=rng.uniform(value_min, value_max),
            wait_sensitivity=rng.uniform(sensitivity_min, sensitivity_max),
            price_sensitivity=rng.uniform(0.85, 1.65),
            patience=rng.uniform(18, 45),
            urgency=rng.uniform(0.4, 1.6),
        )
        for index in range(num_customers)
    ]


def generate_restaurants(
    num_restaurants: int,
    city_size: int,
    price_min: float,
    price_max: float,
    prep_min: float,
    prep_max: float,
):
    rng = _rng(22)
    return [
        Restaurant(
            restaurant_id=index + 1,
            x=rng.uniform(0, city_size),
            y=rng.uniform(0, city_size),
            price=rng.uniform(price_min, price_max),
            prep_time=rng.uniform(prep_min, prep_max),
            quality=rng.uniform(0.8, 1.35),
        )
        for index in range(num_restaurants)
    ]


def generate_agents(num_agents: int, city_size: int):
    rng = _rng(33)
    return [
        Agent(
            agent_id=index + 1,
            x=rng.uniform(0, city_size),
            y=rng.uniform(0, city_size),
        )
        for index in range(num_agents)
    ]


def _distance(a_x: float, a_y: float, b_x: float, b_y: float) -> float:
    return math.dist((a_x, a_y), (b_x, b_y))


def _choose_restaurant(customer: Customer, restaurants: list[Restaurant]) -> Restaurant:
    return max(
        restaurants,
        key=lambda restaurant: (
            restaurant.quality * 14
            - restaurant.price * 0.02
            - _distance(customer.x, customer.y, restaurant.x, restaurant.y) * 0.42
        ),
    )


def _estimate_delivery(
    customer: Customer,
    restaurant: Restaurant,
    agents: list[Agent],
    order_time: float,
    agent_speed: float,
):
    best_agent = None
    best_finish = None
    best_pickup = None
    best_agent_arrival = None

    for agent in agents:
        departure_time = max(agent.available_at, order_time)
        travel_to_restaurant = _distance(agent.x, agent.y, restaurant.x, restaurant.y) / max(agent_speed, 0.1)
        agent_arrival = departure_time + travel_to_restaurant
        pickup_time = max(agent_arrival, order_time + restaurant.prep_time)
        travel_to_customer = _distance(restaurant.x, restaurant.y, customer.x, customer.y) / max(agent_speed, 0.1)
        delivery_finish = pickup_time + travel_to_customer

        if best_finish is None or delivery_finish < best_finish:
            best_agent = agent
            best_finish = delivery_finish
            best_pickup = pickup_time
            best_agent_arrival = agent_arrival

    if best_agent is None:
        raise RuntimeError("No delivery agents available")

    return best_agent, best_agent_arrival, best_pickup, best_finish


def _quote_fee(
    base_fee: float,
    restaurant_distance: float,
    demand_pressure: float,
    congestion_pressure: float,
):
    distance_component = round(restaurant_distance * 0.18, 2)
    demand_component = round(base_fee * (0.12 + demand_pressure * 0.08), 2)
    congestion_component = round(congestion_pressure * 3.75, 2)
    final_fee = round(max(3.0, base_fee + distance_component + demand_component + congestion_component), 2)
    return {
        "base_fee": round(base_fee, 2),
        "distance_component": distance_component,
        "demand_component": demand_component,
        "congestion_component": congestion_component,
        "final_fee": final_fee,
    }


def _customer_order_probability(customer: Customer, restaurant: Restaurant, quoted_fee: float, estimated_wait: float) -> float:
    willingness = (
        1.5
        + customer.value * 2.8
        + customer.urgency * 2.3
        + restaurant.quality * 1.2
        - quoted_fee * customer.price_sensitivity * 0.08
        - estimated_wait * customer.wait_sensitivity * 0.06
        - restaurant.price * 0.005
    )
    noise = _rng(9100 + customer.customer_id).uniform(-0.9, 0.9)
    return logistic((willingness + noise) / 1.6)


def simulate_market(
    customers: Iterable[Customer],
    restaurants: Iterable[Restaurant],
    agents: Iterable[Agent],
    base_fee: float,
    alpha_distance: float,
    beta_demand: float,
    commission_rate: float,
    agent_speed: float,
):
    customers = list(customers)
    restaurants = list(restaurants)
    agents = [replace(agent) for agent in agents]
    restaurants = list(restaurants)
    orders = []
    placed_orders = 0
    accepted_orders = 0
    total_revenue = 0.0
    total_wait = 0.0
    total_queue_delay = 0.0
    total_attempted_wait = 0.0
    fee_samples = []
    customer_probabilities = []

    for idx, customer in enumerate(customers):
        order_time = round(idx * 0.35, 2)
        restaurant = _choose_restaurant(customer, restaurants)
        restaurant_distance = _distance(customer.x, customer.y, restaurant.x, restaurant.y)
        queued_orders = max(0, placed_orders - accepted_orders)
        demand_pressure = min(1.4, placed_orders / max(1, len(customers)) + customer.urgency * 0.15)
        congestion_pressure = min(2.0, queued_orders / max(1, len(agents)))
        quote = _quote_fee(base_fee, restaurant_distance, demand_pressure, congestion_pressure)

        nearest_agent, agent_arrival, pickup_time, finish_time = _estimate_delivery(
            customer,
            restaurant,
            agents,
            order_time,
            agent_speed,
        )

        estimated_wait = finish_time - order_time
        order_probability = _customer_order_probability(customer, restaurant, quote["final_fee"], estimated_wait)
        wants_order = _rng(9000 + idx).random() < order_probability

        if wants_order:
            placed_orders += 1
            fee_samples.append(quote["final_fee"])
            wait_threshold = customer.patience * (1.05 + (customer.urgency - 1) * 0.12)
            is_completed = estimated_wait <= wait_threshold or order_probability > 0.9

            if is_completed:
                agent = nearest_agent
                departure_time = max(agent.available_at, order_time)
                travel_to_restaurant = _distance(agent.x, agent.y, restaurant.x, restaurant.y) / max(agent_speed, 0.1)
                agent_arrival = departure_time + travel_to_restaurant
                pickup_time = max(agent_arrival, order_time + restaurant.prep_time)
                travel_to_customer = _distance(restaurant.x, restaurant.y, customer.x, customer.y) / max(agent_speed, 0.1)
                delivery_finish = pickup_time + travel_to_customer
                queue_delay = max(0.0, pickup_time - (order_time + restaurant.prep_time))

                agent.available_at = delivery_finish
                agent.x = customer.x
                agent.y = customer.y
                agent.orders_completed += 1

                platform_revenue = round(quote["final_fee"] * commission_rate, 2)
                accepted_orders += 1
                total_revenue += platform_revenue
                total_wait += delivery_finish - order_time
                total_queue_delay += queue_delay

                orders.append(
                    {
                        "order_id": idx + 1,
                        "customer_id": customer.customer_id,
                        "restaurant_id": restaurant.restaurant_id,
                        "agent_id": agent.agent_id,
                        "order_time": order_time,
                        "placed": True,
                        "accepted": True,
                        "decision_probability": round(order_probability, 3),
                        "quoted_fee": quote["final_fee"],
                        "base_fee": quote["base_fee"],
                        "distance_component": quote["distance_component"],
                        "demand_component": quote["demand_component"],
                        "congestion_component": quote["congestion_component"],
                        "estimated_wait": round(delivery_finish - order_time, 2),
                        "queue_delay": round(queue_delay, 2),
                        "platform_revenue": platform_revenue,
                        "restaurant_x": round(restaurant.x, 2),
                        "restaurant_y": round(restaurant.y, 2),
                        "customer_x": round(customer.x, 2),
                        "customer_y": round(customer.y, 2),
                    }
                )
            else:
                total_attempted_wait += estimated_wait
                orders.append(
                    {
                        "order_id": idx + 1,
                        "customer_id": customer.customer_id,
                        "restaurant_id": restaurant.restaurant_id,
                        "agent_id": None,
                        "order_time": order_time,
                        "placed": True,
                        "accepted": False,
                        "decision_probability": round(order_probability, 3),
                        "quoted_fee": quote["final_fee"],
                        "base_fee": quote["base_fee"],
                        "distance_component": quote["distance_component"],
                        "demand_component": quote["demand_component"],
                        "congestion_component": quote["congestion_component"],
                        "estimated_wait": round(estimated_wait, 2),
                        "queue_delay": 0.0,
                        "platform_revenue": 0.0,
                        "restaurant_x": round(restaurant.x, 2),
                        "restaurant_y": round(restaurant.y, 2),
                        "customer_x": round(customer.x, 2),
                        "customer_y": round(customer.y, 2),
                    }
                )
        else:
            orders.append(
                {
                    "order_id": idx + 1,
                    "customer_id": customer.customer_id,
                    "restaurant_id": restaurant.restaurant_id,
                    "agent_id": None,
                    "order_time": order_time,
                    "placed": False,
                    "accepted": False,
                    "decision_probability": round(order_probability, 3),
                    "quoted_fee": quote["final_fee"],
                    "base_fee": quote["base_fee"],
                    "distance_component": quote["distance_component"],
                    "demand_component": quote["demand_component"],
                    "congestion_component": quote["congestion_component"],
                    "estimated_wait": round(estimated_wait, 2),
                    "queue_delay": 0.0,
                    "platform_revenue": 0.0,
                    "restaurant_x": round(restaurant.x, 2),
                    "restaurant_y": round(restaurant.y, 2),
                    "customer_x": round(customer.x, 2),
                    "customer_y": round(customer.y, 2),
                }
            )
        customer_probabilities.append(order_probability)

    total_customers = len(customers)
    demand_rate = (placed_orders / total_customers) * 100 if total_customers else 0.0
    acceptance_rate = (accepted_orders / placed_orders) * 100 if placed_orders else 0.0
    service_rate = (accepted_orders / total_customers) * 100 if total_customers else 0.0
    avg_wait = (total_wait / accepted_orders) if accepted_orders else 0.0
    avg_queue_delay = (total_queue_delay / accepted_orders) if accepted_orders else 0.0
    avg_quote = (sum(fee_samples) / len(fee_samples)) if fee_samples else base_fee
    active_agents = sum(1 for agent in agents if agent.orders_completed > 0)

    summary = {
        "total_customers": total_customers,
        "placed_orders": placed_orders,
        "total_orders": placed_orders,
        "accepted_orders": accepted_orders,
        "rejected_orders": placed_orders - accepted_orders,
        "attempt_rate": round(demand_rate, 2),
        "acceptance_rate": round(acceptance_rate, 2),
        "service_rate": round(service_rate, 2),
        "revenue": round(total_revenue, 2),
        "avg_wait": round(avg_wait, 2),
        "avg_queue_delay": round(avg_queue_delay, 2),
        "avg_quoted_fee": round(avg_quote, 2),
        "active_agents": active_agents,
        "fleet_utilization": round((accepted_orders / max(1, len(agents))) * 100, 2),
        "pricing": {
            "base_fee": round(base_fee, 2),
            "avg_quoted_fee": round(avg_quote, 2),
            "distance_multiplier": alpha_distance,
            "demand_multiplier": beta_demand,
            "commission_rate": commission_rate,
        },
        "dispatch": {
            "avg_queue_delay": round(avg_queue_delay, 2),
            "active_agents": active_agents,
            "total_agents": len(agents),
        },
        "market_temperature": round(sum(customer_probabilities) / len(customer_probabilities) * 100 if customer_probabilities else 0, 2),
    }

    return {
        "orders": orders,
        "summary": summary,
    }


def run_simulation(
    customers: Iterable[Customer],
    restaurants: Iterable[Restaurant],
    agents: Iterable[Agent],
    base_fee: float,
    alpha_distance: float,
    beta_demand: float,
    commission_rate: float,
    agent_speed: float,
):
    return simulate_market(
        customers,
        restaurants,
        agents,
        base_fee=base_fee,
        alpha_distance=alpha_distance,
        beta_demand=beta_demand,
        commission_rate=commission_rate,
        agent_speed=agent_speed,
    )["orders"]


def orders_to_dataframe(orders):
    try:
        import pandas as pd
    except Exception as exc:  # pragma: no cover - optional dependency
        raise RuntimeError("pandas is required to convert orders to a dataframe") from exc

    return pd.DataFrame(orders)
