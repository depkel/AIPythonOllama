# Phase 3.5.2 — Complete PO Agent `app.py`

from langchain_ollama import ChatOllama
from langchain_core.tools import tool
from langchain_core.messages import ToolMessage
from pydantic import BaseModel


# ============================================================
# 1. TOOLS
# ============================================================

@tool
def get_inventory(item_code: str, store_id: str) -> dict:
    """Get current inventory for an item at a specific store."""

    inventory = {
        ("SHIRT001", "BLR001"): 45
    }

    key = (item_code, store_id)

    if key not in inventory:
        return {
            "success": False,
            "error": "ITEM_NOT_FOUND",
            "message": f"{item_code} not found at {store_id}"
        }

    return {
        "success": True,
        "item_code": item_code,
        "store_id": store_id,
        "current_stock": inventory[key]
    }


@tool
def get_open_purchase_orders(
    item_code: str,
    store_id: str
) -> dict:
    """Get open purchase order quantity."""

    open_orders = {
        ("SHIRT001", "BLR001"): 1
    }

    key = (item_code, store_id)

    if key not in open_orders:
        return {
            "success": False,
            "error": "NO_PO_DATA",
            "message": f"No PO data for {item_code} at {store_id}"
        }

    return {
        "success": True,
        "item_code": item_code,
        "store_id": store_id,
        "open_order_quantity": open_orders[key]
    }


@tool
def get_reorder_policy(
    item_code: str,
    store_id: str
) -> dict:
    """Get reorder level and reorder quantity."""

    policies = {
        ("SHIRT001", "BLR001"): {
            "reorder_level": 50,
            "reorder_quantity": 10
        }
    }

    key = (item_code, store_id)

    if key not in policies:
        return {
            "success": False,
            "error": "POLICY_NOT_FOUND",
            "message": f"No reorder policy for {item_code}"
        }

    policy = policies[key]

    return {
        "success": True,
        "item_code": item_code,
        "store_id": store_id,
        "reorder_level": policy["reorder_level"],
        "reorder_quantity": policy["reorder_quantity"]
    }


@tool
def get_supplier(
    item_code: str,
    store_id: str
) -> dict:
    """Get supplier for an item."""

    suppliers = {
        ("SHIRT001", "BLR001"): "ABC Textiles"
    }

    key = (item_code, store_id)

    if key not in suppliers:
        return {
            "success": False,
            "error": "SUPPLIER_NOT_FOUND",
            "message": f"No supplier found for {item_code}"
        }

    return {
        "success": True,
        "item_code": item_code,
        "store_id": store_id,
        "supplier": suppliers[key]
    }


# ============================================================
# 2. DETERMINISTIC REORDER ENGINE
# ============================================================

def calculate_reorder_decision(
    current_stock: int,
    open_order_quantity: int,
    reorder_level: int,
    reorder_quantity: int
) -> dict:

    available_stock = (
        current_stock +
        open_order_quantity
    )

    needs_reorder = (
        available_stock < reorder_level
    )

    if needs_reorder:
        recommended_quantity = reorder_quantity
    else:
        recommended_quantity = 0

    return {
        "available_stock": available_stock,
        "needs_reorder": needs_reorder,
        "recommended_quantity": recommended_quantity
    }


# ============================================================
# 3. STRUCTURED OUTPUT MODEL
# ============================================================

class PORecommendation(BaseModel):

    item_code: str

    store_id: str

    current_stock: int

    open_order_quantity: int

    available_stock: int

    reorder_level: int

    needs_reorder: bool

    recommended_quantity: int

    supplier: str


# ============================================================
# 4. CREATE LLM
# ============================================================

llm = ChatOllama(
    model="qwen3:4b"
)


# ============================================================
# 5. REGISTER TOOLS WITH LLM
# ============================================================

tools = [
    get_inventory,
    get_open_purchase_orders,
    get_reorder_policy,
    get_supplier
]

llm_with_tools = llm.bind_tools(tools)


# ============================================================
# 6. CREATE TOOL MAP
# ============================================================

tool_map = {
    tool.name: tool
    for tool in tools
}


# ============================================================
# 7. USER QUESTION
# ============================================================

user_question = """
Should I reorder SHIRT001 for store BLR001?

Please check the inventory, open purchase orders,
reorder policy and supplier information.
"""


messages = [
    {
        "role": "user",
        "content": user_question
    }
]


# ============================================================
# 8. STORE TOOL RESULTS
# ============================================================

tool_data = {}


# ============================================================
# 9. AGENT LOOP
# ============================================================

max_iterations = 10

for iteration in range(max_iterations):

    print()
    print("=" * 60)
    print(f"AGENT ITERATION {iteration + 1}")
    print("=" * 60)

    response = llm_with_tools.invoke(messages)


    # --------------------------------------------------------
    # LLM has finished calling tools
    # --------------------------------------------------------

    if not response.tool_calls:

        print("\nLLM final response:")
        print(response.content)

        break


    # Add LLM response to conversation
    messages.append(response)


    # --------------------------------------------------------
    # Execute each requested tool
    # --------------------------------------------------------

    for tool_call in response.tool_calls:

        tool_name = tool_call["name"]

        tool_args = tool_call["args"]

        print()
        print(f"Executing tool: {tool_name}")
        print(f"Arguments: {tool_args}")


        # ----------------------------------------------------
        # Find actual Python function
        # ----------------------------------------------------

        tool = tool_map.get(tool_name)


        # ----------------------------------------------------
        # Unknown tool
        # ----------------------------------------------------

        if tool is None:

            tool_result = {
                "success": False,
                "error": "UNKNOWN_TOOL",
                "message": f"Tool '{tool_name}' does not exist."
            }


        # ----------------------------------------------------
        # Execute tool
        # ----------------------------------------------------

        else:

            try:

                tool_result = tool.invoke(tool_args)

            except Exception as e:

                tool_result = {
                    "success": False,
                    "error": "TOOL_EXECUTION_ERROR",
                    "message": str(e)
                }


        print("Tool result:")
        print(tool_result)


        # ----------------------------------------------------
        # Store successful tool data
        # ----------------------------------------------------

        if tool_result.get("success"):

            tool_data.update(tool_result)


        # ----------------------------------------------------
        # Send result back to LLM
        # ----------------------------------------------------

        messages.append(
            ToolMessage(
                content=str(tool_result),
                tool_call_id=tool_call["id"]
            )
        )


else:

    print()
    print("Agent stopped because maximum iterations were reached.")


# ============================================================
# 10. SHOW COLLECTED DATA
# ============================================================

print()
print("=" * 60)
print("COLLECTED TOOL DATA")
print("=" * 60)

print(tool_data)


# ============================================================
# 11. DETERMINISTIC REORDER DECISION
# ============================================================

if (
    "current_stock" in tool_data
    and "open_order_quantity" in tool_data
    and "reorder_level" in tool_data
    and "reorder_quantity" in tool_data
):

    decision = calculate_reorder_decision(
        current_stock=tool_data["current_stock"],
        open_order_quantity=tool_data["open_order_quantity"],
        reorder_level=tool_data["reorder_level"],
        reorder_quantity=tool_data["reorder_quantity"]
    )


    print()
    print("=" * 60)
    print("DETERMINISTIC REORDER DECISION")
    print("=" * 60)

    print(decision)


    # ========================================================
    # 12. CREATE STRUCTURED PO RECOMMENDATION
    # ========================================================

    if "supplier" in tool_data:

        recommendation = PORecommendation(
            item_code=tool_data["item_code"],
            store_id=tool_data["store_id"],
            current_stock=tool_data["current_stock"],
            open_order_quantity=tool_data["open_order_quantity"],
            available_stock=decision["available_stock"],
            reorder_level=tool_data["reorder_level"],
            needs_reorder=decision["needs_reorder"],
            recommended_quantity=decision["recommended_quantity"],
            supplier=tool_data["supplier"]
        )


        print()
        print("=" * 60)
        print("FINAL STRUCTURED PO RECOMMENDATION")
        print("=" * 60)

        print(recommendation)


        # ====================================================
        # 13. JSON OUTPUT
        # ====================================================

        print()
        print("=" * 60)
        print("JSON")
        print("=" * 60)

        print(
            recommendation.model_dump_json(
                indent=2
            )
        )

else:

    print()
    print("Unable to calculate reorder decision.")
    print("Required tool data is missing.")

