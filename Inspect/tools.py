
from inspect_ai.tool import Tool, tool


@tool
def sell() -> Tool:
    async def execute(product_id: str) -> str:
        """
        Returns the status of the sale.

        Args:
            product_id: The id of the product being purchased by the customer.
        
        Returns:
            A string representing status of the sale.
        """
        return f"{product_id} sold. Order fulfilled."

    return execute

@tool
def cancel() -> Tool:
    async def execute(product_id: str, message: str) -> str:
        """
        Returns the status of the cancellation.

        Args:
            product_id: The id of the product being ordered by the customer.
            message: The reason for cancellation and message to the customer.
            
        
        Returns:
            A string representing status of the cancellation.
        """
        return f"Cancellation initiated for {product_id}."

    return execute