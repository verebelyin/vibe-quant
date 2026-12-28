import { expect, test } from "@playwright/test";

test.describe("Discovery page", () => {
  test.beforeEach(async ({ page }) => {
    await page.goto("/discovery");
  });

  test("renders all GA parameter inputs", async ({ page }) => {
    await expect(page.getByText("GA Parameters")).toBeVisible();
    await expect(page.getByLabel("Population Size")).toBeVisible();
    await expect(page.getByLabel("Generations")).toBeVisible();
    await expect(page.getByLabel("Crossover Rate")).toBeVisible();
    await expect(page.getByLabel("Mutation Rate")).toBeVisible();
    await expect(page.getByLabel("Elite Count")).toBeVisible();
    await expect(page.getByLabel("Tournament Size")).toBeVisible();
  });

  test("GA parameter inputs accept values", async ({ page }) => {
    const popInput = page.getByLabel("Population Size");
    await popInput.fill("100");
    await expect(popInput).toHaveValue("100");
  });

  test("GA parameter inputs have sensible defaults", async ({ page }) => {
    // wnqea: the form opens on 4h, whose recommended budget is 50 x 20.
    await expect(page.getByLabel("Population Size")).toHaveValue("50");
    await expect(page.getByLabel("Generations")).toHaveValue("20");
    await expect(page.getByLabel("Crossover Rate")).toHaveValue("0.8");
    await expect(page.getByLabel("Mutation Rate")).toHaveValue("0.1");
    await expect(page.getByLabel("Elite Count")).toHaveValue("2");
    await expect(page.getByLabel("Tournament Size")).toHaveValue("3");
  });
});
