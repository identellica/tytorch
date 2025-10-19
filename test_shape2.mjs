import { torch } from './dist/index.js';

// Use flat array + reshape
const t1 = torch.tensor([2.0, 1.0, 0.1, 0.5, 2.5, 0.3]).reshape([2, 3]);
console.log("Shape:", t1.shape);
console.log("toArray:", t1.toArray());

const targets = torch.tensor([0, 1], { dtype: 'long' });
console.log("Targets shape:", targets.shape);

const loss = t1.cross_entropy(targets);
console.log("Loss:", loss.toArray()[0]);
