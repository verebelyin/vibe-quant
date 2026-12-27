import { expect, test } from "@playwright/test";

test.describe("Cross-page workflows", () => {
  test("full navigation cycle through all pages", async ({ page }) => {
    // Start at strategies
    await page.goto("/strategies");
    await expect(page.getByRole("heading", { name: "Strategy Management" })).toBeVisible();

    // Discovery
    await page.getByRole("link", { name: "Discovery" }).click();
    await expect(page.getByRole("heading", { name: "Discovery" })).toBeVisible();

    // Backtest
    await page.getByRole("link", { name: "Backtest Launch" }).click();
    await expect(page.getByRole("heading", { name: /backtest/i }).first()).toBeVisible();

    // Results
    await page.getByRole("link", { name: "Results Analysis" }).click();
    await expect(page.getByRole("heading", { name: "Results Analysis" })).toBeVisible();

    // Paper Trading
    await page.getByRole("link", { name: "Paper Trading" }).click();
    await expect(page.getByRole("heading", { name: "Paper Trading" })).toBeVisible();

    // Data
    await page.getByRole("link", { name: "Data Management" }).click();
    await expect(page.getByText(/data status|coverage|symbols/i).first()).toBeVisible();

    // Settings
    await page.getByRole("link", { name: "Settings" }).click();
    await expect(page.getByRole("heading", { name: "Settings" })).toBeVisible();
  });
});
