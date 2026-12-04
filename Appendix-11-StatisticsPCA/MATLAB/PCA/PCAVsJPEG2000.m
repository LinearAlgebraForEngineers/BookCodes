%% Image compression comparison: PCA versus JPEG 2000
%
% PCA ranks:
%   k = 15, 7, 2
%
% The original image is used at its native resolution.
% JPEG 2000 reconstructions are selected to have approximately
% the same PSNR as the corresponding PCA reconstructions.
%
% PCA storage assumes double-precision coefficients.
% JPEG 2000 storage uses actual encoded file sizes.
%
% Figures:
%   Figure 1: PCA and JPEG 2000 reconstructions
%   Figure 2: Compression ratio comparison

clear;
close all;
clc;

%% 1. Load original image (native resolution)

I = imread('cameraman.tif');

if ndims(I) == 3
    I = rgb2gray(I);
end

% Convert to double without resizing
I = im2double(I);

[m,n] = size(I);
numPixels = m*n;

% Original image size: uncompressed 8-bit grayscale
originalBytes = numPixels;

fprintf('Original image size: %d x %d pixels\n',m,n);

outputDir = 'compression_results';

if ~exist(outputDir,'dir')
    mkdir(outputDir);
end

%% 2. Compute SVD

mu = mean(I,1);
X = I - mu;

[U,S,V] = svd(X,'econ');

%% 3. PCA: generate reconstructions for selected ranks

selectedK = [15 7 2];

numTargets = length(selectedK);

pcaImages = cell(1,numTargets);

pcaCR = zeros(1,numTargets);
pcaPSNR = zeros(1,numTargets);
pcaError = zeros(1,numTargets);
pcaBytes = zeros(1,numTargets);

for i = 1:numTargets

    k = selectedK(i);

    % Rank-k reconstruction
    Xrec = U(:,1:k)*S(1:k,1:k)*V(:,1:k)';

    Ipca = Xrec + mu;

    % Clip intensities to valid display range
    Ipca = min(max(Ipca,0),1);

    pcaImages{i} = Ipca;

    % PCA storage model:
    % mean vector + U + singular values + V
    storedValues = n + k*(m+n+1);

    % Double precision: 8 bytes per coefficient
    compressedBytes = 8*storedValues;

    pcaBytes(i) = compressedBytes;

    pcaCR(i) = originalBytes/compressedBytes;

    % Reconstruction quality
    mse = mean((I(:)-Ipca(:)).^2);

    pcaPSNR(i) = 10*log10(1/mse);

    pcaError(i) = norm(I-Ipca,'fro')/norm(I,'fro');

end

%% 4. JPEG 2000: generate candidate reconstructions

candidateRatios = 1:100;

numCandidates = length(candidateRatios);

jp2PSNR_all = zeros(1,numCandidates);
jp2CR_all = zeros(1,numCandidates);
jp2Error_all = zeros(1,numCandidates);
jp2Bytes_all = zeros(1,numCandidates);

jp2Images_all = cell(1,numCandidates);

tempJp2File = fullfile(outputDir,'temp.jp2');

for j = 1:numCandidates

    r = candidateRatios(j);

    % Compress image
    imwrite(I,tempJp2File,'jp2', ...
        'Mode','lossy', ...
        'CompressionRatio',r);

    % Read reconstructed image
    Ijp2 = im2double(imread(tempJp2File));

    % Actual encoded file size
    fileInfo = dir(tempJp2File);
    compressedBytes = fileInfo.bytes;

    jp2Bytes_all(j) = compressedBytes;

    jp2CR_all(j) = originalBytes/compressedBytes;

    % Reconstruction quality
    mse = mean((I(:)-Ijp2(:)).^2);

    jp2PSNR_all(j) = 10*log10(1/mse);

    jp2Error_all(j) = norm(I-Ijp2,'fro')/norm(I,'fro');

    jp2Images_all{j} = Ijp2;

end

%% 5. Match JPEG 2000 quality to PCA quality

jp2Images = cell(1,numTargets);

jp2Ratio = zeros(1,numTargets);
jp2CR = zeros(1,numTargets);
jp2PSNR = zeros(1,numTargets);
jp2Error = zeros(1,numTargets);
jp2Bytes = zeros(1,numTargets);

jp2QualityDifference = zeros(1,numTargets);

for i = 1:numTargets

    % Find JPEG 2000 candidate with closest PSNR to PCA
    [~,idx] = min(abs(jp2PSNR_all-pcaPSNR(i)));

    jp2Ratio(i) = candidateRatios(idx);

    jp2Images{i} = jp2Images_all{idx};

    jp2CR(i) = jp2CR_all(idx);
    jp2PSNR(i) = jp2PSNR_all(idx);
    jp2Error(i) = jp2Error_all(idx);
    jp2Bytes(i) = jp2Bytes_all(idx);

    jp2QualityDifference(i) = jp2PSNR(i)-pcaPSNR(i);

    % Save selected JPEG 2000 reconstruction
    filename = sprintf('JPEG2000_match_k_%02d.jp2',selectedK(i));

    imwrite(I,tempJp2File,'jp2', ...
        'Mode','lossy', ...
        'CompressionRatio',jp2Ratio(i));

    copyfile(tempJp2File,fullfile(outputDir,filename));

end

%% 6. Figure 1: Display PCA and JPEG 2000 reconstructions

figure('Name','Figure 1: PCA versus JPEG 2000', ...
       'Color','w', ...
       'Position',[100 100 850 650]);

tiledlayout(numTargets,2, ...
    'TileSpacing','compact', ...
    'Padding','compact');

for i = 1:numTargets

    % PCA reconstruction
    nexttile;

    imshow(pcaImages{i},[]);
    axis image;

    title(sprintf('PCA: k=%d, PSNR=%.2f dB', ...
        selectedK(i),pcaPSNR(i)), ...
        'FontSize',10);

    % JPEG 2000 reconstruction
    nexttile;

    imshow(jp2Images{i},[]);
    axis image;

    title(sprintf('JPEG 2000: R=%d, PSNR=%.2f dB', ...
        jp2Ratio(i),jp2PSNR(i)), ...
        'FontSize',10);

end

%% 7. Figure 2: Compare compression ratios as points

figure('Name','Figure 2: Compression ratio comparison', ...
       'Color','w', ...
       'Position',[150 150 750 450]);

plot(selectedK,pcaCR,'o-', ...
    'LineWidth',1.5,'MarkerSize',8);

hold on;

plot(selectedK,jp2CR,'s-', ...
    'LineWidth',1.5,'MarkerSize',8);

xlabel('PCA rank k');
ylabel('Compression ratio');

legend('PCA','JPEG 2000','Location','best');

xticks(sort(selectedK));
set(gca,'XDir','reverse');

grid on;

title('Compression ratios at approximately equal PSNR');

%% 8. Numerical results

compressionAdvantage = jp2CR./pcaCR;

compressionDifferencePercent = ...
    100*(jp2CR-pcaCR)./pcaCR;

Results = table( ...
    selectedK(:), ...
    pcaPSNR(:), ...
    jp2PSNR(:), ...
    jp2QualityDifference(:), ...
    pcaCR(:), ...
    jp2CR(:), ...
    compressionDifferencePercent(:), ...
    pcaBytes(:), ...
    jp2Bytes(:), ...
    pcaError(:), ...
    jp2Error(:), ...
    'VariableNames',{ ...
    'PCA_Rank', ...
    'PCA_PSNR', ...
    'JP2_PSNR', ...
    'PSNR_Difference', ...
    'PCA_CR', ...
    'JP2_CR', ...
    'CR_Difference_Percent', ...
    'PCA_Bytes', ...
    'JP2_Bytes', ...
    'PCA_Error', ...
    'JP2_Error'});

disp(Results);

%% 9. Save results

writetable(Results, ...
    fullfile(outputDir,'matched_quality_results.csv'));

fprintf('\nComparison completed.\n');
fprintf('Original image: %d x %d pixels\n',m,n);
fprintf('Results saved in folder: %s\n',outputDir);