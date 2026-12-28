from __future__ import annotations

import os
from datetime import UTC, datetime
from decimal import Decimal
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest
from eth_account import Account

from vibe_quant.ethereal.execution_client import (
    EIP712_ORDER_TYPES,
    ETHEREAL_TESTNET_CHAIN_ID,
    ConfigurationError,
    EIP712OrderData,
    EtherealAPIError,
    EtherealConfig,
    EtherealExecutionClient,
    EtherealOrder,
    OrderSide,
    OrderStatus,
    OrderType,
    generate_nonce,
    sign_order,
)

# Test private key (DO NOT USE IN PRODUCTION)
# This is a well-known test key from eth-account docs
TEST_PRIVATE_KEY = "0xaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"
TEST_WALLET_ADDRESS = Account.from_key(TEST_PRIVATE_KEY).address


def _mock_http(client: EtherealExecutionClient, verb: str, response: MagicMock) -> AsyncMock:
    mock_http = AsyncMock(spec=httpx.AsyncClient)
    setattr(mock_http, verb, AsyncMock(return_value=response))
    mock_http.is_closed = False
    client._client = mock_http
    return mock_http


class TestEtherealConfig:
    def test_from_env_missing_key(self) -> None:
        with (
            patch.dict(os.environ, {}, clear=True),
            pytest.raises(ConfigurationError, match="ETHEREAL_PRIVATE_KEY"),
        ):
            EtherealConfig.from_env()

    def test_from_env_success(self) -> None:
        env = {"ETHEREAL_PRIVATE_KEY": TEST_PRIVATE_KEY}
        with patch.dict(os.environ, env, clear=True):
            config = EtherealConfig.from_env()

        assert config.private_key == TEST_PRIVATE_KEY

    def test_api_base_testnet(self) -> None:
        config = EtherealConfig(private_key=TEST_PRIVATE_KEY, testnet=True)
        assert "etherealtest" in config.api_base

    def test_api_base_mainnet(self) -> None:
        config = EtherealConfig(private_key=TEST_PRIVATE_KEY, testnet=False)
        assert "ethereal.trade" in config.api_base

    def test_chain_id_testnet(self) -> None:
        config = EtherealConfig(private_key=TEST_PRIVATE_KEY, testnet=True)
        assert config.chain_id == ETHEREAL_TESTNET_CHAIN_ID

    def test_chain_id_mainnet(self) -> None:
        config = EtherealConfig(private_key=TEST_PRIVATE_KEY, testnet=False)
        assert config.chain_id == 1


class TestEtherealOrder:
    def test_limit_order_requires_price(self) -> None:
        with pytest.raises(ValueError, match="Limit orders require a price"):
            EtherealOrder(
                symbol="BTC-USD",
                side=OrderSide.BUY,
                order_type=OrderType.LIMIT,
                quantity=Decimal("0.1"),
            )

    def test_quantity_must_be_positive(self) -> None:
        with pytest.raises(ValueError, match="Quantity must be positive"):
            EtherealOrder(
                symbol="BTC-USD",
                side=OrderSide.BUY,
                order_type=OrderType.MARKET,
                quantity=Decimal("0"),
            )


class TestEIP712Signing:
    def test_generate_nonce_format(self) -> None:
        nonce = generate_nonce()
        assert isinstance(nonce, int)
        assert nonce > 0
        # Should be roughly current time in milliseconds
        assert nonce > 1_000_000_000_000  # After year 2001

    def test_eip712_order_data_to_message(self) -> None:
        order_data = EIP712OrderData(
            symbol="BTC-USD",
            side=1,
            order_type="market",
            quantity="0.1",
            price="0",
            nonce=12345,
            expiry=1700000000,
            reduce_only=False,
        )

        msg = order_data.to_message_data()

        assert msg["symbol"] == "BTC-USD"
        assert msg["side"] == 1
        assert msg["orderType"] == "market"
        assert msg["quantity"] == "0.1"
        assert msg["nonce"] == 12345

    def test_sign_order_produces_signature(self) -> None:
        order_data = EIP712OrderData(
            symbol="BTC-USD",
            side=1,
            order_type="market",
            quantity="0.1",
            price="0",
            nonce=12345,
            expiry=1700000000,
            reduce_only=False,
        )

        signature = sign_order(
            order_data=order_data,
            private_key=TEST_PRIVATE_KEY,
            chain_id=ETHEREAL_TESTNET_CHAIN_ID,
            verifying_contract="0x0000000000000000000000000000000000000000",
        )

        assert len(signature) == 130  # 65 bytes = 130 hex chars
        assert all(c in "0123456789abcdef" for c in signature)

    def test_sign_order_deterministic(self) -> None:
        order_data = EIP712OrderData(
            symbol="BTC-USD",
            side=1,
            order_type="limit",
            quantity="1.0",
            price="50000.00",
            nonce=99999,
            expiry=1700000000,
            reduce_only=True,
        )

        sig1 = sign_order(
            order_data=order_data,
            private_key=TEST_PRIVATE_KEY,
            chain_id=ETHEREAL_TESTNET_CHAIN_ID,
            verifying_contract="0x0000000000000000000000000000000000000000",
        )

        sig2 = sign_order(
            order_data=order_data,
            private_key=TEST_PRIVATE_KEY,
            chain_id=ETHEREAL_TESTNET_CHAIN_ID,
            verifying_contract="0x0000000000000000000000000000000000000000",
        )

        assert sig1 == sig2

    def test_different_orders_different_signatures(self) -> None:
        order1 = EIP712OrderData(
            symbol="BTC-USD",
            side=1,
            order_type="market",
            quantity="0.1",
            price="0",
            nonce=12345,
            expiry=1700000000,
            reduce_only=False,
        )

        order2 = EIP712OrderData(
            symbol="ETH-USD",  # Different symbol
            side=1,
            order_type="market",
            quantity="0.1",
            price="0",
            nonce=12345,
            expiry=1700000000,
            reduce_only=False,
        )

        sig1 = sign_order(
            order_data=order1,
            private_key=TEST_PRIVATE_KEY,
            chain_id=ETHEREAL_TESTNET_CHAIN_ID,
            verifying_contract="0x0000000000000000000000000000000000000000",
        )

        sig2 = sign_order(
            order_data=order2,
            private_key=TEST_PRIVATE_KEY,
            chain_id=ETHEREAL_TESTNET_CHAIN_ID,
            verifying_contract="0x0000000000000000000000000000000000000000",
        )

        assert sig1 != sig2

    def test_eip712_types_structure(self) -> None:
        assert "Order" in EIP712_ORDER_TYPES

        order_fields = {f["name"] for f in EIP712_ORDER_TYPES["Order"]}
        assert "symbol" in order_fields
        assert "side" in order_fields
        assert "quantity" in order_fields
        assert "nonce" in order_fields


class TestEtherealExecutionClient:
    @pytest.fixture
    def config(self) -> EtherealConfig:
        return EtherealConfig(private_key=TEST_PRIVATE_KEY, testnet=True)

    @pytest.fixture
    def client(self, config: EtherealConfig) -> EtherealExecutionClient:
        return EtherealExecutionClient(config=config)

    def test_from_env(self) -> None:
        env = {"ETHEREAL_PRIVATE_KEY": TEST_PRIVATE_KEY}
        with patch.dict(os.environ, env, clear=True):
            client = EtherealExecutionClient.from_env()

        assert client.config.private_key == TEST_PRIVATE_KEY

    def test_prepare_order_data(self, client: EtherealExecutionClient) -> None:
        order = EtherealOrder(
            symbol="BTC-USD",
            side=OrderSide.BUY,
            order_type=OrderType.MARKET,
            quantity=Decimal("0.5"),
        )

        order_data = client._prepare_order_data(order)

        assert order_data.symbol == "BTC-USD"
        assert order_data.side == 1
        assert order_data.quantity == "0.5"
        assert order_data.nonce > 0

    @pytest.mark.asyncio
    async def test_place_order_success(self, client: EtherealExecutionClient) -> None:
        mock_response = MagicMock()
        mock_response.raise_for_status = MagicMock()
        mock_response.json.return_value = {
            "orderId": "order-123",
            "status": "pending",
        }

        mock_http = _mock_http(client, "post", mock_response)

        order = EtherealOrder(
            symbol="BTC-USD",
            side=OrderSide.BUY,
            order_type=OrderType.MARKET,
            quantity=Decimal("0.1"),
            client_order_id="my-order-1",
        )

        result = await client.place_order(order)

        assert result.order_id == "order-123"
        assert result.client_order_id == "my-order-1"
        assert result.status == OrderStatus.PENDING

        mock_http.post.assert_called_once()
        call_args = mock_http.post.call_args
        assert "/orders" in call_args.args[0]
        payload = call_args.kwargs["json"]
        assert "signature" in payload
        assert payload["wallet"] == TEST_WALLET_ADDRESS

    @pytest.mark.asyncio
    async def test_place_order_api_error(self, client: EtherealExecutionClient) -> None:
        mock_response = MagicMock()
        mock_response.status_code = 400
        mock_response.text = "Invalid order"
        mock_response.raise_for_status.side_effect = httpx.HTTPStatusError(
            "Bad Request", request=MagicMock(), response=mock_response
        )

        _mock_http(client, "post", mock_response)

        order = EtherealOrder(
            symbol="BTC-USD",
            side=OrderSide.BUY,
            order_type=OrderType.MARKET,
            quantity=Decimal("0.1"),
        )

        with pytest.raises(EtherealAPIError, match="Order placement failed"):
            await client.place_order(order)

    @pytest.mark.asyncio
    async def test_cancel_order_success(self, client: EtherealExecutionClient) -> None:
        mock_response = MagicMock()
        mock_response.raise_for_status = MagicMock()

        mock_http = _mock_http(client, "request", mock_response)

        result = await client.cancel_order("order-123")

        assert result is True
        mock_http.request.assert_called_once()
        call_args = mock_http.request.call_args
        assert call_args.args[0] == "DELETE"
        assert "/orders/order-123" in call_args.args[1]

    @pytest.mark.asyncio
    async def test_cancel_order_not_found(self, client: EtherealExecutionClient) -> None:
        mock_response = MagicMock()
        mock_response.status_code = 404
        mock_response.raise_for_status.side_effect = httpx.HTTPStatusError(
            "Not Found", request=MagicMock(), response=mock_response
        )

        _mock_http(client, "request", mock_response)

        result = await client.cancel_order("nonexistent")

        assert result is False

    @pytest.mark.asyncio
    async def test_get_orders(self, client: EtherealExecutionClient) -> None:
        mock_response = MagicMock()
        mock_response.raise_for_status = MagicMock()
        mock_response.json.return_value = {
            "orders": [
                {"orderId": "order-1", "symbol": "BTC-USD", "status": "open"},
                {"orderId": "order-2", "symbol": "ETH-USD", "status": "filled"},
            ]
        }

        _mock_http(client, "get", mock_response)

        orders = await client.get_orders()

        assert len(orders) == 2
        assert orders[0]["orderId"] == "order-1"

    @pytest.mark.asyncio
    async def test_get_orders_with_filter(self, client: EtherealExecutionClient) -> None:
        mock_response = MagicMock()
        mock_response.raise_for_status = MagicMock()
        mock_response.json.return_value = {"orders": []}

        mock_http = _mock_http(client, "get", mock_response)

        await client.get_orders(symbol="BTC-USD", status=OrderStatus.OPEN)

        call_args = mock_http.get.call_args
        params = call_args.kwargs["params"]
        assert params["symbol"] == "BTC-USD"
        assert params["status"] == "open"

    @pytest.mark.asyncio
    async def test_get_fills(self, client: EtherealExecutionClient) -> None:
        mock_response = MagicMock()
        mock_response.raise_for_status = MagicMock()
        mock_response.json.return_value = {
            "fills": [
                {
                    "fillId": "fill-1",
                    "orderId": "order-1",
                    "symbol": "BTC-USD",
                    "side": 1,
                    "quantity": "0.1",
                    "price": "50000.00",
                    "fee": "0.15",
                    "timestamp": 1700000000000,
                }
            ]
        }

        _mock_http(client, "get", mock_response)

        start_time = datetime(2023, 11, 1, tzinfo=UTC)
        fills = await client.get_fills("BTC-USD", start_time)

        assert len(fills) == 1
        assert fills[0].fill_id == "fill-1"
        assert fills[0].symbol == "BTC-USD"
        assert fills[0].side == OrderSide.BUY
        assert fills[0].quantity == Decimal("0.1")
        assert fills[0].price == Decimal("50000.00")
        assert fills[0].fee == Decimal("0.15")

    @pytest.mark.asyncio
    async def test_get_fills_with_end_time(self, client: EtherealExecutionClient) -> None:
        mock_response = MagicMock()
        mock_response.raise_for_status = MagicMock()
        mock_response.json.return_value = {"fills": []}

        mock_http = _mock_http(client, "get", mock_response)

        start = datetime(2023, 11, 1, tzinfo=UTC)
        end = datetime(2023, 11, 15, tzinfo=UTC)
        await client.get_fills("BTC-USD", start, end)

        call_args = mock_http.get.call_args
        params = call_args.kwargs["params"]
        assert "endTime" in params

    @pytest.mark.asyncio
    async def test_close(self, client: EtherealExecutionClient) -> None:
        mock_http = AsyncMock(spec=httpx.AsyncClient)
        mock_http.is_closed = False
        mock_http.aclose = AsyncMock()
        client._client = mock_http

        await client.close()

        mock_http.aclose.assert_called_once()
        assert client._client is None

    @pytest.mark.asyncio
    async def test_close_already_closed(self, client: EtherealExecutionClient) -> None:
        mock_http = AsyncMock(spec=httpx.AsyncClient)
        mock_http.is_closed = True
        client._client = mock_http

        await client.close()

        mock_http.aclose.assert_not_called()


class TestOrderSideEnum:
    def test_sell_value(self) -> None:
        assert int(OrderSide.SELL) == 2
