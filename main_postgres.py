from typing import Dict
import pulp
import psycopg2
from psycopg2.extras import RealDictCursor


def optimize_shipments(
    warehouses: list[str],
    destinations: list[str],
    total_shipments: int,
    target_distribution: Dict[str, float],
    distribution_tolerance: float,
    shipment_capacity: Dict[str, Dict[str, int]],
    warehouse_cost: Dict[str, float],
    shipment_cost: Dict[str, Dict[str, float]],
    target_delivery_days: int,
    delivery_tolerance: float,
    delivery_estimate: Dict[str, Dict[str, int]],
) -> pulp.LpProblem:
    problem = pulp.LpProblem("Shipment_Optimization", pulp.LpMinimize)

    # DECISION VARIABLES
    shipment_count = {
        (i, j): pulp.LpVariable(
            f"shipment_count_{i}_{j}",
            lowBound=0,
            upBound=shipment_capacity[i][j],
            cat="Integer",
        )
        for i in warehouses
        for j in destinations
    }

    # warehouse_usage[i] = binary variable indicating if warehouse i is used
    warehouse_usage = pulp.LpVariable.dicts("warehouse_usage", warehouses, cat="Binary")

    # DEPENDENT VARIABLES
    distribution_slack = pulp.LpVariable.dicts(
        "distribution_slack",
        destinations,
        lowBound=-distribution_tolerance,
        upBound=distribution_tolerance,
        cat="Continuous",
    )

    # CALCULATED PARAMETERS
    delivery_target_failure = {
        (i, j): 1 if delivery_estimate[i][j] > target_delivery_days else 0
        for i in warehouses
        for j in destinations
    }

    # OBJECTIVE FUNCTION
    total_cost = pulp.lpSum(
        [
            shipment_count[(i, j)] * shipment_cost[i][j]
            for i in warehouses
            for j in destinations
        ]
    ) + pulp.lpSum([warehouse_usage[i] * warehouse_cost[i] for i in warehouses])
    problem += total_cost, "Total_Cost"

    # CONSTRAINTS
    # Total shipments constraint
    problem += (
        pulp.lpSum([shipment_count[(i, j)] for i in warehouses for j in destinations])
        == total_shipments,
        "Total_Shipments",
    )

    # Warehouse usage constraints
    for i in warehouses:
        for j in destinations:
            problem += (
                shipment_count[(i, j)] <= shipment_capacity[i][j] * warehouse_usage[i],
                f"Warehouse_Usage_{i}_{j}",
            )

    # Distribution constraints with slack
    for j in destinations:
        problem += (
            pulp.lpSum([shipment_count[(i, j)] for i in warehouses])
            == total_shipments * (target_distribution[j] + distribution_slack[j]),
            f"Distribution_{j}",
        )

    # Delivery target constraints
    for j in destinations:
        failed_shipments = pulp.lpSum(
            [
                delivery_target_failure[(i, j)] * shipment_count[(i, j)]
                for i in warehouses
            ]
        )

        total_to_dest = pulp.lpSum([shipment_count[(i, j)] for i in warehouses])

        problem += (
            failed_shipments <= delivery_tolerance * total_to_dest,
            f"Delivery_Target_{j}",
        )

    return problem


def print_solution(
    problem: pulp.LpProblem,
    warehouses: list[str],
    destinations: list[str],
    total_shipments: int,
    target_distribution: Dict[str, float],
    warehouse_cost: Dict[str, float],
    shipment_cost: Dict[str, Dict[str, float]],
    target_delivery_days: int,
    delivery_estimate: Dict[str, Dict[str, int]],
) -> None:
    """
    Pretty print the solution of the shipment optimization problem.
    """
    if problem.status != pulp.LpStatusOptimal:
        print(f"Solution Status: {pulp.LpStatus[problem.status]}")
        print("No optimal solution found.")
        return

    print("=" * 80)
    print("SHIPMENT OPTIMIZATION SOLUTION")
    print("=" * 80)
    print(f"Status: {pulp.LpStatus[problem.status]}")
    print(f"Total Cost: ${problem.objective.value():,.2f}\n")

    # Extract solution values
    shipment_counts = {}
    warehouse_usage = {}

    for v in problem.variables():
        if v.name.startswith("shipment_count_"):
            # Parse warehouse and destination from variable name
            parts = v.name.replace("shipment_count_", "").split("_")
            i, j = parts[0], parts[1]
            shipment_counts[(i, j)] = int(v.varValue)
        elif v.name.startswith("warehouse_usage_"):
            i = v.name.replace("warehouse_usage_", "")
            warehouse_usage[i] = int(v.varValue)

    # Print warehouse usage and costs
    print("WAREHOUSE USAGE:")
    print("-" * 80)
    fixed_cost_total = 0
    for i in warehouses:
        status = "ACTIVE" if warehouse_usage.get(i, 0) == 1 else "INACTIVE"
        cost = warehouse_cost[i] * warehouse_usage.get(i, 0)
        fixed_cost_total += cost
        print(f"  Warehouse {i}: {status:8s}  Fixed Cost: ${cost:,.2f}")
    print(f"  Total Fixed Costs: ${fixed_cost_total:,.2f}\n")

    # Print shipment routing table
    print("SHIPMENT ROUTING:")
    print("-" * 80)

    # Header
    header = f"  {'From':8s} -> {'To':8s} | {'Shipments':>10s} | {'Unit Cost':>10s} | {'Total Cost':>12s}"
    print(header)
    print("  " + "-" * 76)

    variable_cost_total = 0
    for i in warehouses:
        for j in destinations:
            count = shipment_counts.get((i, j), 0)
            if count > 0:
                unit_cost = shipment_cost[i][j]
                total_cost = count * unit_cost
                variable_cost_total += total_cost
                print(
                    f"  {i:8s} -> {j:8s} | {count:10d} | ${unit_cost:9.2f} | ${total_cost:11.2f}"
                )

    print("  " + "-" * 76)
    print(f"  {'Total Variable Costs:':32s} ${variable_cost_total:11,.2f}\n")

    # Print destination distribution
    print("DESTINATION DISTRIBUTION:")
    print("-" * 80)
    print(
        f"  {'Destination':12s} | {'Shipments':>10s} | {'Actual %':>9s} | {'Target %':>9s} | {'Deviation':>10s}"
    )
    print("  " + "-" * 76)

    for j in destinations:
        dest_total = sum(shipment_counts.get((i, j), 0) for i in warehouses)
        actual_pct = (dest_total / total_shipments) * 100 if total_shipments > 0 else 0
        target_pct = target_distribution.get(j, 0) * 100
        deviation = actual_pct - target_pct
        print(
            f"  {j:12s} | {dest_total:10d} | {actual_pct:8.2f}% | {target_pct:8.2f}% | {deviation:+9.2f}%"
        )

    print("  " + "-" * 76)
    print(f"  {'TOTAL':12s} | {total_shipments:10d} | {100.0:8.2f}% |\n")

    # Print delivery time statistics
    print("DELIVERY TIME STATISTICS:")
    print("-" * 80)
    print(f"  Target Delivery Days: {target_delivery_days}\n")

    # Overall statistics
    total_delivery_days = 0
    on_time_shipments = 0
    late_shipments = 0

    for i in warehouses:
        for j in destinations:
            count = shipment_counts.get((i, j), 0)
            if count > 0:
                days = delivery_estimate[i][j]
                total_delivery_days += days * count
                if days <= target_delivery_days:
                    on_time_shipments += count
                else:
                    late_shipments += count

    avg_delivery_days = (
        total_delivery_days / total_shipments if total_shipments > 0 else 0
    )
    on_time_pct = (
        (on_time_shipments / total_shipments * 100) if total_shipments > 0 else 0
    )
    late_pct = (late_shipments / total_shipments * 100) if total_shipments > 0 else 0

    print("  Overall:")
    print(f"    Average Delivery Time: {avg_delivery_days:.2f} days")
    print(f"    On-Time Shipments:     {on_time_shipments:,} ({on_time_pct:.2f}%)")
    print(f"    Late Shipments:        {late_shipments:,} ({late_pct:.2f}%)\n")

    # Per-destination statistics
    print(
        f"  {'Destination':12s} | {'Avg Days':>9s} | {'On-Time':>10s} | {'Late':>10s} | {'Late %':>9s}"
    )
    print("  " + "-" * 76)

    for j in destinations:
        dest_total = sum(shipment_counts.get((i, j), 0) for i in warehouses)
        if dest_total > 0:
            dest_delivery_days = sum(
                shipment_counts.get((i, j), 0) * delivery_estimate[i][j]
                for i in warehouses
            )
            dest_avg = dest_delivery_days / dest_total

            dest_on_time = sum(
                shipment_counts.get((i, j), 0)
                for i in warehouses
                if delivery_estimate[i][j] <= target_delivery_days
            )
            dest_late = dest_total - dest_on_time
            dest_late_pct = (dest_late / dest_total * 100) if dest_total > 0 else 0

            print(
                f"  {j:12s} | {dest_avg:9.2f} | {dest_on_time:10,} | {dest_late:10,} | {dest_late_pct:8.2f}%"
            )

    print("=" * 80)


def get_postgres_connection():
    """
    Hardcoded PostgreSQL connection parameters.

    """
    return psycopg2.connect(
        host="localhost",
        database="insights_development",
        user="",
        password="",
        port=5432
    )


def get_data_from_database() -> dict:
    """
    Fetch all optimization parameters from PostgreSQL database.
    Returns a dictionary containing all the parameters.
    """
    conn = get_postgres_connection()
    cursor = conn.cursor(cursor_factory=RealDictCursor)
    
    # Hardcoded scenario IDs for testing
    scenario_ids = [372, 373, 374]
    
    try:
        # Query to get warehouses list from origins joined with scenarios
        cursor.execute("""
            SELECT DISTINCT o.name as warehouse_name
            FROM origins o
            JOIN scenarios s ON s.origin_id = o.id
            WHERE s.id = ANY(%s)
            ORDER BY o.name
        """, (scenario_ids,))
        
        warehouse_rows = cursor.fetchall()
        warehouses = [row['warehouse_name'] for row in warehouse_rows]
        
        if not warehouses:
            warehouses = ["a", "b", "c"]  # Fallback placeholder
        
        # Query to get destinations list from scenario_items grouped by zip_code first 3 digits
        cursor.execute("""
            SELECT 
                LEFT(p.zip_code, 3) as destination,
                AVG(si.price) as avg_price,
                AVG(si.delivery_days) as avg_delivery_days
            FROM scenario_items si
            JOIN scenarios s ON s.id = si.scenario_id
            JOIN packages p ON p.id = si.package_id
            WHERE s.id = ANY(%s)
            GROUP BY LEFT(p.zip_code, 3)
            ORDER BY destination
        """, (scenario_ids,))
        
        destination_rows = cursor.fetchall()
        destinations = [row['destination'] for row in destination_rows]
        
        if not destinations:
            destinations = ["x", "y", "z"]  # Fallback placeholder
        
        # Calculate target distribution based on actual volume per destination
        cursor.execute("""
            SELECT 
                LEFT(p.zip_code, 3) as destination,
                COUNT(*) as package_count
            FROM scenario_items si
            JOIN scenarios s ON s.id = si.scenario_id
            JOIN packages p ON p.id = si.package_id
            WHERE s.id = ANY(%s)
            GROUP BY LEFT(p.zip_code, 3)
        """, (scenario_ids,))
        
        distribution_rows = cursor.fetchall()
        total_packages = sum(row['package_count'] for row in distribution_rows)
        
        # Calculate total shipments from actual data
        total_shipments = total_packages if total_packages > 0
        
        target_distribution = {}
        for row in distribution_rows:
            dest = row['destination']
            target_distribution[dest] = row['package_count'] / total_packages if total_packages > 0 else 0
        
        # TODO: Query to get distribution tolerance from configuration
        distribution_tolerance = 0.1  # Allow 10% tolerance for feasibility
        
        # TODO: Query to get warehouse fixed costs
        # Generate warehouse costs for actual warehouses
        warehouse_cost = {}
        for warehouse in warehouses:
            warehouse_cost[warehouse] = 1000.0  # Default fixed cost
        
        # TODO: Query to get shipment capacity matrix
        # Generate capacity matrix for actual warehouses and destinations
        shipment_capacity = {}
        for warehouse in warehouses:
            shipment_capacity[warehouse] = {}
            for dest in destinations:
                shipment_capacity[warehouse][dest] = 500  # Default capacity
        
        # Query to get shipment costs matrix from scenario_items data
        cursor.execute("""
            SELECT 
                o.name as warehouse_name,
                LEFT(p.zip_code, 3) as destination,
                AVG(si.price) as avg_price
            FROM scenario_items si
            JOIN scenarios s ON s.id = si.scenario_id
            JOIN origins o ON o.id = s.origin_id
            JOIN packages p ON p.id = si.package_id
            WHERE s.id = ANY(%s)
            GROUP BY o.name, LEFT(p.zip_code, 3)
            ORDER BY o.name, destination
        """, (scenario_ids,))
        
        shipment_cost_rows = cursor.fetchall()
        
        # Build shipment cost matrix from query results
        shipment_cost = {}
        for warehouse in warehouses:
            shipment_cost[warehouse] = {}
            for dest in destinations:
                shipment_cost[warehouse][dest] = 10.0  # Default cost
        
        # Update with actual data from query
        for row in shipment_cost_rows:
            warehouse = row['warehouse_name']
            dest = row['destination']
            price = float(row['avg_price']) if row['avg_price'] else 10.0
            if warehouse in shipment_cost and dest in shipment_cost[warehouse]:
                shipment_cost[warehouse][dest] = price
        
        # TODO: Query to get target delivery days from configuration
        target_delivery_days = 3  # Placeholder
        
        # TODO: Query to get delivery tolerance from configuration  
        delivery_tolerance = 0.2  # Placeholder
        
        # Query to get delivery time estimates matrix from scenario_items data
        cursor.execute("""
            SELECT 
                o.name as warehouse_name,
                LEFT(p.zip_code, 3) as destination,
                AVG(si.delivery_days) as avg_delivery_days
            FROM scenario_items si
            JOIN scenarios s ON s.id = si.scenario_id
            JOIN origins o ON o.id = s.origin_id
            JOIN packages p ON p.id = si.package_id
            WHERE s.id = ANY(%s) AND si.delivery_days IS NOT NULL
            GROUP BY o.name, LEFT(p.zip_code, 3)
            ORDER BY o.name, destination
        """, (scenario_ids,))
        
        delivery_estimate_rows = cursor.fetchall()
        
        # Build delivery estimate matrix from query results
        delivery_estimate = {}
        for warehouse in warehouses:
            delivery_estimate[warehouse] = {}
            for dest in destinations:
                delivery_estimate[warehouse][dest] = 3  # Default delivery days
        
        # Update with actual data from query
        for row in delivery_estimate_rows:
            warehouse = row['warehouse_name']
            dest = row['destination']
            days = int(row['avg_delivery_days']) if row['avg_delivery_days'] else 3
            if warehouse in delivery_estimate and dest in delivery_estimate[warehouse]:
                delivery_estimate[warehouse][dest] = days
        
        return {
            "warehouses": warehouses,
            "destinations": destinations,
            "total_shipments": total_shipments,
            "target_distribution": target_distribution,
            "distribution_tolerance": distribution_tolerance,
            "shipment_capacity": shipment_capacity,
            "warehouse_cost": warehouse_cost,
            "shipment_cost": shipment_cost,
            "target_delivery_days": target_delivery_days,
            "delivery_tolerance": delivery_tolerance,
            "delivery_estimate": delivery_estimate,
        }
        
    finally:
        cursor.close()
        conn.close()


def main():
    params = get_data_from_database()

    problem = optimize_shipments(**params)
    problem.solve()

    print_solution(
        problem,
        params["warehouses"],
        params["destinations"],
        params["total_shipments"],
        params["target_distribution"],
        params["warehouse_cost"],
        params["shipment_cost"],
        params["target_delivery_days"],
        params["delivery_estimate"],
    )


if __name__ == "__main__":
    main()