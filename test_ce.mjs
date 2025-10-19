import { torch } from './dist/index.js';

// Test 1: Basic 2D input
console.log("Test 1: Basic 2D");
const logits1 = torch.tensor([[2.0, 1.0, 0.1], [0.5, 2.5, 0.3]]);
const targets1 = torch.tensor([0, 1], { dtype: 'long' });
const loss1 = logits1.cross_entropy(targets1);
console.log("Loss:", loss1.toArray()[0]);

// Test 2: With weights - both targets same class
console.log("\nTest 2: With weights");
const logits2 = torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]);
const targets2 = torch.tensor([0, 0], { dtype: 'long' });
const loss_no_weight = logits2.cross_entropy(targets2);
const weights = torch.tensor([2.0, 1.0, 1.0]);
const loss_with_weight = logits2.cross_entropy(targets2, weights);
console.log("No weight:", loss_no_weight.toArray()[0]);
console.log("With weight:", loss_with_weight.toArray()[0]);
console.log("Ratio:", loss_with_weight.toArray()[0] / loss_no_weight.toArray()[0]);

// Test 3: Gradient tracking
console.log("\nTest 3: Gradients");
const logits3 = torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], { requires_grad: true });
const targets3 = torch.tensor([2, 0], { dtype: 'long' });
const loss3 = logits3.cross_entropy(targets3);
console.log("Loss requires_grad:", loss3.requires_grad);
loss3.backward();
console.log("Grad exists:", logits3.grad !== null);
if (logits3.grad) {
  console.log("Grad shape:", logits3.grad.shape);
}
