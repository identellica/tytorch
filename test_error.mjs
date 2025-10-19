import { torch } from './dist/index.js';

try {
  // This should throw an error - invalid shape
  const x = torch.tensor([1.0, 2.0, 3.0, 4.0]);
  const y = x.reshape([2, 3]); // 4 elements can't reshape to 2x3=6
  console.log('No error thrown - unexpected!');
} catch (e) {
  console.log('✅ Error caught successfully!');
  console.log('Error type:', e.constructor.name);
  console.log('Error message:', e.message);
}

console.log('✅ Program continues after error');
